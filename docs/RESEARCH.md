# Can a Pinochle partner learn what a bid means?

Yes in principle. There are two distinct jobs. The sender needs a reason to choose different actions with different private hands. The receiver needs to change what they do in response, in ways that earn points for the team. The same action can help both opponents read the hand. A good strategy will sometimes reveal just enough.

Imagine North could raise by one or jump by three. Suppose a jump tends to accompany strong meld. South can then bid more aggressively with a good trump suit but weak meld. This is an illustrative hypothesis. We have not assigned a meaning to either bid. It can be valuable for South to infer something even if North is simply bidding its own strength. That is weaker evidence than a deliberately coordinated convention.

## What poker established

The published poker results below are controlled matches. Training used simulated self-play. There was no need to sit at a public online table or obtain anyone's private hand histories.

| System | What did the work | Result and scope |
| --- | --- | --- |
| [Pluribus, Brown & Sandholm, Science 2019](https://noambrown.com/papers/19-Science-Superhuman.pdf) | A strategy table over grouped information states, trained with a variant of Monte Carlo counterfactual regret minimization. During play it could refine the blueprint through limited-depth search. | In 10,000 hands of six-player no-limit hold’em against five professionals at a time, the adjusted estimate was +48 milli-big-blinds per hand, standard error 25. That is about +4.8 big blinds per 100 hands. |
| [ReBeL, Brown et al., NeurIPS 2020, Table 1 and Appendix](https://arxiv.org/pdf/2007.13544) | Public belief states include probability distributions over each player's possible private hands. The poker policy and value networks each use six 1,536-wide hidden layers, card embeddings, GELU and layer normalization. Search uses CFR. | The heads-up model's estimate against Dong Kim was +165 ± 69 milli-big-blinds per hand over 7,500 hands. This is a different game and opponent pool. |

At a poker decision, counterfactual regret asks how much better each available move would have done against the rest of the strategy, weighted by how the decision is reached. Actions with high positive accumulated regret get more probability. A bluff can emerge because the opponent must respond to the *range* of hands taking an action. A player who sometimes bets weak hands can still have a strong betting range.

The useful poker lesson is to reason over the possible hands behind a public action. A team that pools both Pinochle hands would solve a different game. Even though our team rewards sum to zero, there are four decision makers with separate private knowledge. ReBeL's two-player guarantee does not carry over by simply relabeling the teams.

## Closer experiments

- [Simple is Better, bridge bidding](https://realworld-sdm.github.io/paper/42.pdf) trained a competitive bidding policy from self-play with seat-specific auction history and reported a 0.41 IMP per board edge against WBridge5 over 64 boards. The sample was small. A double-dummy solver scored contracts, so this was a bidding study. No explicit hand-prediction loss was needed for the main result.
- [Bridge Bidding via Deep Reinforcement Learning and Belief Monte Carlo Search](https://www.ieee-jas.com/article/doi/10.1109/JAS.2024.124488) combined supervised initialization, self-play and search informed by predicted hidden cards. It reported a 0.98 IMP per deal advantage over WBridge5 across 10,000 deals. This motivates testing an auxiliary belief model, while keeping a control without it.
- [Other-Play, Hu et al., ICML 2020](https://arxiv.org/abs/2003.02979) studies coordination with unseen partners in Hanabi. Training copies can invent mutually intelligible conventions that break with a new partner. Naive suit permutation is problematic here because Q♠ and J♦ have special roles in meld.

## Testing Echo

[Echo](GPU.md#echo) receives the acting seat’s current view and its own history of previous hands. An association between bids and card strength alone cannot establish signaling.

- Change only the opening bid on matched deals and compare the partner’s four-card transfer. Measure whether the response benefits the partnership.
- Hide one part of the history and compare the same checkpoint from both sides. This measures dependence on that input. Other public information may reveal the same events.
- Compare A+A, B+B and both orders of A+B against a fixed opponent. Test unfamiliar partners separately from unfamiliar opponents.
