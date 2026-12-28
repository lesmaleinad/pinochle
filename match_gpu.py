"""Play complete matches on the GPU. Compact the live rows after each hand."""
import ctypes
from time import perf_counter
from contextlib import suppress
import weakref
import numpy as np
from gpu import Arena, BIAS, MEMORY_BIAS, CUDA, HAND_FEATURES, MAX_PRIOR, X, Y, F, I, U, blas, cp
from gpu_eval import ci, replay
from house import Match, TARGET, FLOOR, RULES, LEGACY_RULES, MATCH_RULES

PACKED_BIAS = cp.ElementwiseKernel(
    "float16 b, raw float16 history, raw int32 keys, int32 width, int32 channels","float16 a",
    """int r=i/width, c=i%width;
    float h=c<channels ? float(history[keys[r]*channels+c]) : 0.f;
    a=fmaxf(float(a)+float(b)+h,0.f);""","pino_packed_bias")


def packed_rows(n, guests):
    # Budget an even seat split plus slack for dealer and policy skew.
    def rows(seats):
        return ((n*seats//4+n//10+255)//256)*256
    return rows(4-guests), rows(1)


class CapturedGemm:
    """CuPy resets the BLAS stream on every matmul, which is disallowed in capture.
    Bind one dedicated handle to the capture stream before recording any calls.
    """
    def __init__(self, stream):
        self.handle = cp.cuda.cublas.create()
        weakref.finalize(self, cp.cuda.cublas.destroy, self.handle)
        cp.cuda.cublas.setStream(self.handle, stream.ptr)
        self.gemm = ctypes.CDLL(str(blas/'cublas64_12.dll')).cublasGemmEx
        ptr, integer = ctypes.c_void_p, ctypes.c_int
        self.gemm.argtypes = [ptr,integer,integer,integer,integer,integer,
            ptr,ptr,integer,integer,ptr,integer,integer,ptr,ptr,integer,integer,integer,integer]
        self.one = ctypes.c_float(1)
        self.zero = ctypes.c_float(0)

    def __call__(self, x, w, dest):
        half = cp.cuda.runtime.CUDA_R_16F
        m,k = x.shape
        n = w.shape[1]
        # Row-major XW is column-major W^T X^T. All inputs and outputs are contiguous.
        status = self.gemm(self.handle,0,0,n,m,k,ctypes.byref(self.one),
            w.data.ptr,half,n,x.data.ptr,half,k,ctypes.byref(self.zero),dest.data.ptr,half,n,
            cp.cuda.cublas.CUBLAS_COMPUTE_32F,cp.cuda.cublas.CUBLAS_GEMM_DEFAULT)
        if status:
            raise RuntimeError(f'Captured GEMM failed with status {status}')


def rewards(result, timeout_loss=.1):
    winner = result[:, 8:9]
    teams = cp.arange(2, dtype='i')[None,:]
    diff = result[:, :2] - result[:, 1::-1]
    timeout = cp.where(diff == 0, 0., cp.where(diff > 0, .1, -timeout_loss))
    return cp.where(winner < 0, timeout, cp.where(winner == teams, 1., -1.)).astype('f')


def settle(info, ids, scores, results, rules=RULES):
    """Resolve both ways to win before removing completed tables."""
    total = cp.maximum(FLOOR, scores[ids] + info[:, :2])
    scores[ids] = total
    owner = (ids & 1) ^ (1 - info[:, 6])
    i = cp.arange(len(ids), dtype='i')
    won = (info[i, owner] >= info[:, 14]) & (total[i, owner] >= TARGET)
    results[ids, :2] = total
    results[ids, 2] += 1
    results[ids, 3:8] += info[:, 3:8]
    winner = cp.where(won, owner, -1)
    if rules != LEGACY_RULES:
        winner = cp.where(total[i, owner] <= FLOOR, 1 - owner, winner)
    results[ids, 8] = winner
    return winner < 0


# The key encodes (original match, absolute observer seat, completed hands).
# Later hands may already exist during shuffled training. Never read them.
READ_HISTORY = cp.ElementwiseKernel(
    'raw float16 bank, raw int32 keys, int32 cols, int32 offset', 'T out',
    '''int key=keys[i/cols], j=i%cols, turn=key%64, ago=j/256+offset;
    out=ago<turn ? float(bank[((key/64)*63+turn-1-ago)*256+j%256])*rsqrtf(float(turn)) : 0.f;''',
    'pino_prior_hands')


def graph_rows(count, capacity, step=0):
    """Use powers of two for the tail and optional finer steps for large batches."""
    if step and count>step:
        return min(capacity, ((count+step-1)//step)*step)
    return min(capacity,max(128,1 << (count-1).bit_length()))


class Matches(Arena):
    def __init__(self, n, cap, samples=0, *, rules=RULES):
        if rules not in MATCH_RULES:
            raise ValueError('Unknown match rules')
        self.rules = rules
        super().__init__(n, train=bool(samples))
        self.cap, self.samples = cap, samples
        self.graphs = None
        self.contexts = {}
        self.depth=MAX_PRIOR
        self.split_history=0
        self.profile=False
        self.native=self.native_round=False
        self.guests = ()
        self.pack_guests = False
        self.pack_fallbacks = 0
        self.rival_contexts = []
        if samples:
            capacity = n * cap * samples
            self.states = cp.empty((capacity, X), 'e')
            self.actions = cp.empty((capacity, 40), 'B')
            self.origins = cp.empty(capacity, 'i')

    def setup_memory(self, weights, other):
        channels = [w[8].shape[1] if w is not None and len(w)==9 else 0 for w in (weights,other)]
        if any(channels):
            if self.cap>MAX_PRIOR+1:
                raise ValueError('Memory supports at most 64 hands')
            if not hasattr(self,'history'):
                self.history=cp.empty((self.n*4,MAX_PRIOR,HAND_FEATURES),'e')
                self.archive=CUDA.get_function('archive_hand')
                self.hand_rows=cp.empty((self.n*4,HAND_FEATURES),'f')
                if self.samples:
                    self.memory_keys=cp.empty_like(self.origins)
        for side,k in enumerate(channels):
            if k and (side,k) not in self.contexts:
                self.contexts[side,k]=cp.empty((self.n*4,k),'e')
        self.context,self.other_context=[self.contexts.get((side,k)) for side,k in enumerate(channels)]
        return any(channels)

    def project(self, ids, turn, projections):
        # Reuse four projections for all 61 decisions. Graphs reference stable
        # buffers in compact row order, even as individual games finish.
        count=4*len(ids)
        seats=(4*ids[:,None]+cp.arange(4,dtype='i')).ravel()
        if turn:
            prior=cp.empty((count,turn*HAND_FEATURES),'e')
            READ_HISTORY(self.history,seats*64+turn,I(prior.shape[1]),I(0),prior)
        for dest,w in zip((self.context,self.other_context,*self.rival_contexts[1:]),projections):
            if dest is not None:
                if turn:
                    cp.matmul(prior,w[:prior.shape[1]],out=dest[:count])
                else:
                    dest[:count].fill(0)
        return seats

    def prior_hands(self, indices, offset=0, stop=None):
        rows=cp.empty((len(indices),((stop or self.depth)-offset)*HAND_FEATURES),'f')
        READ_HISTORY(self.history,self.memory_keys[indices],I(rows.shape[1]),I(offset),rows)
        return rows

    def history_batches(self, order, mini):
        # Preserve shuffled minibatches. Only rows with older hands need a
        # second matrix product. Find all of them before entering the loop.
        split=self.split_history
        if not 0<split<self.depth:
            for i in range(0,len(order),mini):
                yield self.prior_hands(order[i:i+mini]),None,None
            return
        late=cp.flatnonzero(self.memory_keys[order]%64>split).astype('i')
        starts=cp.arange(0,len(order)+mini,mini,dtype='i')
        bounds=cp.searchsorted(late,starts).get()
        for j,i in enumerate(range(0,len(order),mini)):
            idx=order[i:i+mini]
            prefix=self.prior_hands(idx,stop=split)
            rows=late[bounds[j]:bounds[j+1]]-i
            older=self.prior_hands(idx[rows],offset=split) if len(rows) else None
            yield prefix,rows,older
            del prefix,rows,older

    def enable_graphs(self, *, step=0, fused=False, skip_last=False, compact=False):
        if not self.samples:
            raise ValueError("Graphs require training storage")
        if step<0 or step%128:
            raise ValueError("Graph step must be zero or a multiple of 128")
        self.graph_step=step
        self.observe_half=CUDA.get_function('observeHalf') if fused else None
        self.skip_last=skip_last
        self.compact=compact
        self.advance_raw=CUDA.get_function('advanceRaw')
        self.advance_pool=CUDA.get_function('advancePool')
        self.round_status=cp.empty(3,'i')
        self.live=self.round_status[:2]
        self.collect_match=CUDA.get_function('collectMatch')
        self.settle_match=CUDA.get_function('settleMatch')
        self.compact_match=CUDA.get_function('compactMatch')
        self.graphs = {}
        self.buffers = {}
        self.capture_stream = cp.cuda.Stream(non_blocking=True)
        self.matmul = CapturedGemm(self.capture_stream)

    def enable_memory_graphs(self):
        """Fast path for state-only full matches with prior-hand inputs."""
        self.enable_graphs(step=512,fused=True,skip_last=True,compact=True)
        self.native=True
        self.split_history=16

    def stage_weights(self, weights, *, rival=0):
        # Graphs hold device addresses. Refresh the values once per frozen batch.
        width = weights[0].shape[1]
        shapes = [(X,width),(width,),(width,width),(width,),
                  (width,width),(width,),(width,Y),(Y,)]
        if (len(weights)!=len(shapes) or any(w.shape!=shape or w.dtype!=cp.float16
                for w,shape in zip(weights,shapes))):
            raise ValueError("Captured training requires frozen FP16 policy weights")
        if self.compact and not (self.unguided and self.skip_last):
            raise ValueError("Compact output requires state-only match graphs with forced last trick")
        # Only the policy is needed during rollout. The learner keeps all heads.
        # 80 preserves the 144-column accumulation order on Echo's 5090.
        # At 64 columns cuBLAS changes reduction order for some row counts.
        cols=80 if self.compact else Y
        key=(rival,width,cols) if rival else (width,cols)
        if key not in self.buffers:
            self.buffers[key] = ([cp.empty(s,'e') for s in (*shapes[:6],(width,cols),(cols,))],
                None if rival else cp.empty((2,self.n,width),'e'),cp.empty((self.n,cols),'e'),
                None if self.compact else cp.empty((self.n,Y),'f'))
        stable = self.buffers[key][0]
        for dest, src in zip(stable,weights):
            dest[:] = src[..., :dest.shape[-1]]
        return stable

    def graph_hand(self, weights, seed, mask, prior, match, *, dense=False):
        ids, scores, turn, cap = match
        count = len(ids)
        # Keep the number of graphs bounded as finished tables leave the batch.
        n = self.stride = graph_rows(count,self.n,self.graph_step)
        grid = ((n+127)//128,)
        width = weights[0].shape[1]
        routed = self.pack_guests and self.guests and not dense and n>=2048
        home, away = packed_rows(n,len(self.guests)) if routed else (0,0)
        if routed:
            if not hasattr(self,'pack_index'):
                self.pack_actors = CUDA.get_function('packActors')
                self.pack_index = cp.zeros(self.n,'i')
                self.pack_keys = cp.zeros(2*self.n,'i')
                self.pack_states = cp.zeros((2*self.n,X),'e')
                self.pack_counts = cp.zeros((57,4),'i')
                self.overflow = cp.zeros(1,'i')
            self.pack_counts.fill(0)
            self.overflow.fill(0)
        key = (width,n,mask,self.guided,self.unguided,bool(self.observe_half),self.skip_last,self.compact,
               self.context.shape[1] if self.context is not None else 0,
               len(self.rival_contexts),len(self.guests),home,away)
        if key not in self.graphs:
            _, hidden, last, out = self.buffers[width,weights[7].size]
            states = self.xs.reshape(-1,X)[:61*n].reshape(61,n,X)
            actors = self.seats.ravel()[:61*n].reshape(61,n)
            rivals = []
            pool_args = []
            for slot, context in enumerate(self.rival_contexts, 1):
                other, _, other_last, _ = self.buffers[slot,width,weights[7].size]
                rivals.append((other,context,other_last))
                pool_args.extend((other_last,other[7]))
            # Unused pointers are never selected by advancePool.
            pool_args = tuple(pool_args + [last,weights[7]]*(3-len(rivals)))
            def policy(h, j, params, context, output, keys=None):
                size = h.shape[0]
                for k in range(3):
                    dest = hidden[k%2,:size]
                    self.matmul(h,params[2*k],dest)
                    if k==0 and context is not None:
                        if keys is None:
                            MEMORY_BIAS(params[1],context,actors[j],I(width),I(context.shape[1]),dest)
                        else:
                            PACKED_BIAS(params[1],context,keys,I(width),I(context.shape[1]),dest)
                    else:
                        BIAS(params[2*k+1],dest)
                    h = dest
                self.matmul(h,params[6],output[:size])
                if not self.compact:
                    last[:n] += weights[7]
                    out[:n] = last[:n]
            def decision(j):
                h = states[j]
                if self.observe_half is not None:
                    self.observe_half(((n+3)//4,),(128,),(self.tables,h,I(n),I(mask),actors[j]))
                else:
                    self.observe(((n+3)//4,),(128,),(self.tables,self.x,I(n),I(mask),actors[j]))
                    h[:] = self.x[:n]
                # The last four actors each have just one card. Keep the state,
                # legal action and sample for value learning. log P(forced)=0.
                if self.skip_last and self.unguided and j>=57:
                    if j==57 and not self.compact:
                        out[:n].fill(0)
                elif routed:
                    self.pack_actors(((n+3)//4,),(128,),(self.tables,h,self.pack_states,
                        self.pack_keys,self.pack_index,self.pack_counts[j],self.overflow,
                        I(n),I(len(self.guests)),I(home),I(away)))
                    offset = 0
                    for slot,(params,context,output) in enumerate([(weights,self.context,last),*rivals]):
                        span = slice(offset,offset+(away if slot else home))
                        policy(self.pack_states[span],j,params,context,output,self.pack_keys[span])
                        offset = span.stop
                else:
                    policy(h,j,weights,self.context,last)
                    for params, context, output in rivals:
                        policy(h,j,params,context,output)
                if rivals:
                    self.advance_pool(grid,(128,),(self.tables,last,weights[7],*pool_args,
                        self.records,self.live,I(n),I(j),I(len(self.guests)),self.pack_index if routed else U(0)))
                    return
                if self.compact:
                    self.advance_raw(grid,(128,),(self.tables,last,weights[7],self.records,self.live,I(n),I(j)))
                    return
                self.advance(grid,(128,),(self.tables,out,out,self.records,self.moves,
                    self.estimate,self.live,self.diagnostic,I(n),I(j),I(0),F(0),
                    F(0),I(0),I(0),I(self.guided)))
            # Warm up kernels and cuBLAS on valid tables, then reset the hand.
            self.tables[:n].fill(0)
            self.live.fill(0)
            self.deal(grid,(128,),(self.tables,self.decks,U(seed),I(count),I(0),I(0),
                       ids,scores,I(turn),I(cap),I(n),F(prior),self.deal_flags(3 if self.unguided else 0)))
            cp.cuda.get_current_stream().synchronize()
            with self.capture_stream as stream:
                decision(0)
                stream.synchronize()
                stream.begin_capture()
                try:
                    for j in range(61):
                        decision(j)
                except BaseException:
                    # An invalidated CUDA capture must also be ended before reuse.
                    with suppress(Exception):
                        stream.end_capture()
                    raise
                self.graphs[key] = stream.end_capture()
            if routed:
                self.pack_counts.fill(0)
                self.overflow.fill(0)
        self.tables[:n].fill(0)
        self.live.fill(0)
        self.deal(grid,(128,),(self.tables,self.decks,U(seed),I(count),I(0),I(0),
                   ids,scores,I(turn),I(cap),I(n),F(prior),self.deal_flags(3 if self.unguided else 0)))
        self.graphs[key].launch(cp.cuda.get_current_stream())
        if routed and self.overflow.get()[0]:
            self.pack_fallbacks += 1
            return self.graph_hand(weights,seed,mask,prior,match,dense=True)
        if not self.native_round:
            done, bad = self.live.get()
            if bad or done != count:
                raise RuntimeError("Incomplete or illegal captured hand")
        self.summarize(grid,(128,),(self.tables,self.info,I(count)))
        return self.info[:count]

    def collect(self, ids, seed, turn):
        n = len(ids)
        size = n * self.samples
        slot = slice(self.used, self.used + size)
        if self.native_round:
            self.collect_match(((size+3)//4,),(128,),(ids,self.xs,self.records,self.seats,
                self.states[slot],self.actions[slot],self.origins[slot],self.memory_keys[slot],
                U(seed),I(n),I(self.stride),I(self.samples),I(turn),I(len(self.guests))))
            self.used += size
            return
        indices = cp.empty(size, 'i')
        self.choose(((size+127)//128,), (128,), (self.tables,indices,U(seed),I(n),I(size)))
        if self.stride != n:
            indices += (indices // n) * (self.stride - n)
        self.states[slot] = self.xs.reshape(-1, X)[indices]
        self.actions[slot] = self.records.reshape(-1, 40)[indices]
        self.origins[slot] = ids[indices % self.stride]
        if self.context is not None:
            self.memory_keys[slot]=(4*self.origins[slot]+self.seats.ravel()[indices])*64+turn
        self.used += size

    def finish_round(self, info, ids, scores, result):
        n=len(ids)
        grid=((n+127)//128,)
        remaining=cp.empty_like(ids)
        following=cp.empty_like(ids)
        self.settle_match(grid,(128,),(info,ids,scores,result,remaining,I(n),I(TARGET),
                          I(FLOOR),I(self.rules!=LEGACY_RULES)))
        prefix=cp.cumsum(remaining,dtype='i')
        self.compact_match(grid,(128,),(ids,prefix,following,self.round_status,I(n)))
        done,bad,count=self.round_status.get()
        if bad or done!=n:
            raise RuntimeError("Incomplete or illegal captured hand")
        return following[:count]

    def play_games(self, weights, seed, mode=0, mask=0, prior=1.6, other=None,
                   other_prior=None, start=0, capture=False, count=None):
        count = self.n if count is None else count
        if not 0 < count <= self.n or (mode and count % 2):
            raise ValueError('Invalid match batch')
        if not mode and not self.samples:
            raise ValueError('Need storage for training')
        self.used = 0
        self.padded_rows=0
        if self.guests and (mode or other is not None or len(self.guests)>3 or capture):
            raise ValueError('Expected one to three training guests')
        rivals = [guest(0) for guest in self.guests]
        if rivals:
            other = rivals[0]
        elif other is not None and not mode:
            rivals = [other]
        memory=self.setup_memory(weights,other)
        projections=[w[8] if w is not None and len(w)==9 else None for w in (weights,other)]
        captured = self.graphs is not None and not mode and not start
        self.rival_contexts = []
        for slot, rival in enumerate(rivals, 1):
            if not (captured and self.native and self.compact and self.unguided and
                    len(rival)==len(weights)==9 and rival[0].shape==weights[0].shape
                    and rival[8].shape==weights[8].shape and mask==prior==0):
                raise ValueError('Pool play requires matching state-only compact memory graphs')
            self.stage_weights(rival[:8],rival=slot)
            key = (slot,rival[8].shape[1])
            if key not in self.contexts:
                self.contexts[key] = cp.empty_like(self.other_context)
            self.rival_contexts.append(self.contexts[key])
            if slot>1:
                projections.append(rival[8])
        self.native_round=captured and self.context is not None and self.native and not capture
        if captured:
            weights = self.stage_weights(weights[:8] if memory else weights)
        ids = cp.arange(count, dtype='i')
        scores = cp.zeros((count, 2), 'i')
        # Two match totals, length, five bidding counters, winner (−1 at timeout).
        result = cp.zeros((count, 9), 'i')
        loss = cp.zeros(3, dtype='d')
        logs = [[], []]
        if capture:
            checks = [Match(0, start % 4, self.cap, rules=self.rules) for _ in range(2)]
        for turn in range(self.cap):
            key = (seed + turn * 0x9e3779b97f4a7c15) % (1 << 64)
            match = (ids, scores, turn, self.cap)
            if turn:
                for i, guest in enumerate(self.guests):
                    replacement = guest(turn)
                    if replacement is not rivals[i]:
                        rivals[i] = replacement
                        self.stage_weights(replacement[:8], rival=i+1)
                        projections[i+1] = replacement[8]
            if memory:
                seats=self.project(ids,turn,projections)
            if captured:
                info = self.graph_hand(weights, key, mask, prior, match)
            else:
                info = self.play(weights, key, mode, mask, prior, other, other_prior, start, match=match)
            if not mode:
                self.padded_rows+=self.stride-len(ids)
                self.collect(ids, key, turn)
            else:
                loss += self.diagnostic[:len(ids)].sum(0, dtype='d')
            if capture and not all(m.done for m in checks):
                # Active IDs stay sorted. IDs zero and one can only be in the first two rows.
                for i, side in enumerate(ids[:2].get().tolist()):
                    if side > 1:
                        break
                    m = checks[side]
                    hand = replay(self.decks[i].get(), self.moves[i].get(), self.estimate[i].get(),
                                  info[i].get(), side, (start + turn) % 4, m)
                    hand['before'] = m.scores
                    m.settle()
                    hand['after'] = m.scores
                    logs[side].append(hand)
            if memory and turn+1<self.cap:
                self.archive((len(ids),),(128,),(self.tables,self.hand_rows,I(len(ids))))
                self.history[seats,turn,:]=self.hand_rows[:len(seats)]
            if self.native_round:
                ids=self.finish_round(info,ids,scores,result)
            else:
                remaining = settle(info, ids, scores, result, self.rules)
                ids = ids[remaining]
            if not len(ids):
                break
        if memory and not mode:
            # No sample in this batch can use a lag beyond the longest game.
            self.depth=next(k for k in (8,16,32,MAX_PRIOR) if k>=turn)
        self.rounds=turn+1
        if capture:
            for side, m in enumerate(checks):
                row = result[side].get()
                if (m.scores != row[:2].tolist() or len(logs[side]) != row[2]
                        or (m.winner if m.winner is not None else -1) != row[8]):
                    raise RuntimeError("Match replay disagrees with CPU")
                logs[side] = dict(hands=logs[side], winner=m.winner, total=m.scores)
        return result, loss, logs

    def train_games(self, model, seed, rate, prior, mini, aux, entropy, mask, timeout_loss=.1, bid_anchor=0.,
                    *, rival=None, one_team=False):
        if self.unguided:
            prior=aux=bid_anchor=0.
            mask=0
        start=perf_counter()
        fallback_start=self.pack_fallbacks
        result, _, _ = self.play_games(model.frozen(), seed, mask=mask, prior=prior, other=rival)
        played=perf_counter()
        winner = result[:, 8]
        outcomes = cp.ascontiguousarray(rewards(result,timeout_loss)[self.origins[:self.used]])
        order = cp.random.RandomState(seed & 0xffffffff).permutation(self.used).astype('i')
        if self.guests:
            if one_team or not self.native_round:
                raise ValueError('Guest play requires the native path')
            seat = (self.memory_keys[:self.used] >> 6) & 3
            ids = self.origins[:self.used]
            first = (ids >> 2) & 3
            invalid = seat == first
            for i in range(len(self.guests)-1):
                invalid |= seat == ((first + 1 + ((ids >> 4)+i)%3) & 3)
            if bool(invalid.any()):
                raise RuntimeError('Guest action in learner samples')
            metrics_guest_samples = self.used
        elif rival is not None or one_team:
            # Keep the same one-team sampling rule for the matched control.
            # The original row is stable across hands and CUDA compaction.
            team = (self.memory_keys[order] >> 6) & 1
            order = order[team == ((self.origins[order] >> 2) & 1)]
        # Spread the remainder across minibatches to avoid a tiny last update.
        steps = (len(order) + mini - 1) // mini
        width = (len(order) + steps - 1) // steps
        metrics = self.update(model, order, self.states, self.actions, rate, prior, width,
                              aux, entropy, outcomes=outcomes, bid_anchor=bid_anchor)
        if self.rules != LEGACY_RULES:
            metrics['floor_ends'] = int((result[:, :2] <= FLOOR).any(axis=1).sum())
        if self.unguided:
            metrics.pop('belief',None)
        if self.guests:
            metrics['learner_samples'] = metrics_guest_samples
        elif rival is not None or one_team:
            metrics['learner_samples'] = len(order)
            metrics['learner_wins'] = int((winner == ((cp.arange(self.n) >> 2) & 1)).sum())
        if self.profile:
            # Compaction and loss reporting already synchronize. No new GPU waits.
            end=perf_counter()
            hands=self.used//self.samples
            metrics['profile']=dict(games_per_second=round(self.n/(end-start)),
                hands_per_second=round(hands/(end-start)),rounds=self.rounds,
                rollout_ms=round(1000*(played-start),2),learn_ms=round(1000*(end-played),2),
                updates=steps,padded_rows=self.padded_rows,history_depth=self.depth,
                row_utilization=round(hands/(hands+self.padded_rows),5),
                pool_mib=round(cp.get_default_memory_pool().total_bytes()/2**20))
            if self.guests and self.pack_guests:
                metrics['profile']['dense_retries']=self.pack_fallbacks-fallback_start
        return self.used // self.samples, int((winner < 0).sum()), metrics


def evaluate(arena, weights, seed, groups, prior, opponents, raw, sampled=(),compact=False,rules_bot=True):
    tests = [('Full history', 1, 0, None, None), ('Partner bids hidden', 1, 1, None, None),
             ('Varied raises', 2, 0, None, None), ('Varied masked', 2, 1, None, None)]
    if compact:
        tests=tests[:1] if rules_bot else []
    for prefix,mode,pool in [('',3,opponents),('Sampled ',7,sampled)]:
        for name,other,scale,*settings in pool:
            tests.append((prefix+name,mode,0,other,scale,*settings))
    rows, replays = [], {}
    for name, mode, mask, other, scale, *settings in tests:
        arena.unguided_opponent=bool(settings[0]) if settings else False
        parts = []
        loss = np.zeros(3)
        for start in range(0, groups, arena.n//2):
            count = min(arena.n, 2*(groups-start))
            result, sums, logs = arena.play_games(weights, seed, mode, mask, prior, other,
                                                  scale, start, start==0, count)
            if not start:
                replays[name] = logs
            parts.append(result.get())
            loss += sums.get()
        games = raw[name] = np.concatenate(parts)
        delta = (games[:, 0] - games[:, 1]).astype(float)
        delta[1::2] *= -1
        margins = delta.reshape(-1, 2).mean(1)
        timeout = games[:, 8] < 0
        wins = games[:, 8] == np.arange(len(games)) % 2
        shares = (wins + .5*timeout).reshape(-1, 2).mean(1)
        labels = ('voluntary_bids','opportunities','jumps','contracts','made')
        auction = dict(zip(labels, map(int, games[:, 3:8].sum(0))))
        row = dict(name=name, share=float(shares.mean()), ci=ci(shares), margin=float(margins.mean()),
                   margin_ci=ci(margins), auction=auction, hands=int(games[:,2].sum()),
                   matches=len(games), wins=int(wins.sum()), cutoffs=int(timeout.sum()),
                   timeout_leads=int((timeout & (delta>0)).sum()),
                   timeout_ties=int((timeout & (delta==0)).sum()),
                   auction_loss=float(loss[0]/max(1,loss[2])), count_loss=float(loss[1]/max(1,loss[2])),
                   decisions=int(loss[2]))
        if arena.rules != LEGACY_RULES:
            floor = (games[:, :2] <= FLOOR).any(axis=1)
            row.update(floor_ends=int(floor.sum()), floor_wins=int((wins & floor).sum()))
        if mask:
            effect = normal - margins
            row.update(lift=float(effect.mean()), lift_ci=ci(effect))
        else:
            normal = margins
        rows.append(row)
    return rows, replays
