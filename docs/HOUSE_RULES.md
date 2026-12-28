# Partnership Pinochle at this table

The current match version is `single-48-match-v5`. Both the [Python reference](../house.py) and [GPU simulator](../match_gpu.py) use full points.

## Auction, partnership and scoring

- Play a match between two fixed partnerships. Start each team at zero. Deal 12 cards to each player from a shuffled 48-card deck. Move the opening bid one seat each hand.
- Take exactly one trip around the table, clockwise from left of the dealer. The opener must bid 250 or more. The remaining three seats may pass or bid strictly higher, in steps of 25. Jumps are allowed. A bid of 1,000 leaves only pass for any remaining seats. Opening at 250 can signal weakness, but is binding if all others pass. The forced opening and 1,000 ceiling are working house choices.
- If the bidding team makes its contract, add all its earned points. A team bidding 350 and earning 420 adds 420. Earning 340 instead subtracts 350.
- **At −2,000 or below, the other team immediately wins**, regardless of its score or who took the bid. Record the losing score as −2,000. This also applies on hand 64, before timeout scoring.
- Otherwise, win by making your own contract and finishing the hand at 2,000 or more. A team making its bid at 2,110 wins even if the other team has 2,135. Reaching the target on defense, or remaining above it after missing a bid, keeps the game going.

## Passing and meld

The bidder names any trump suit without needing a marriage. Their partner sends four cards privately. The bidder returns any four from the resulting 16, including any received cards. Everyone displays all qualifying meld after the exchange. Cards stay in the hand for play. Opposite partners pool points, but each meld is formed in one hand.

| Meld | Single | Double |
| --- | ---: | ---: |
| Trump nine | 10 | 20 |
| Off-trump K and Q of the same suit | 20 | 40 |
| Trump K and Q | 40 | 80 |
| Trump A, 10, K, Q, J | 150 | 1,500 |
| Q♠ and J♦ | 40 | 300 |
| One ace in each suit | 100 | 1,000 |
| One king in each suit | 80 | 800 |
| One queen in each suit | 60 | 600 |
| One jack in each suit | 40 | 400 |

A run includes its own marriage. A single run with a second trump marriage earns 190. Cards can help score melds in other categories. For example, the same Q♠ can score in pinochle, queens around and a spade marriage.

## Trick play

The bidder leads the first of 12 tricks. The winner leads the next. High to low is A, 10, K, Q, J, 9. The first copy wins ties. Trump beats the led suit.

1. Follow the led suit whenever possible. Beat the highest card of that suit already played if you can, even over a partner and even if a trump is winning. Any higher card in that suit is legal. If none is higher, play any card in that suit. This includes a trump lead.
2. When void and holding trump, play any winning trump. If another trump is already winning, beat it if possible. If none of your trumps can win, play any trump.
3. When unable to follow or trump, discard any card.

With spades trump, after J♥ and 9♠, a player holding A♥ and 9♥ must play A♥. The spade still wins over the ace. After J♥, K♥ and 9♠, a player holding Q♥ and 9♥ can play either.

With hearts trump and no spades, J♥ can beat A♠ or overtrump 9♥ even when you hold 10♥.

Captured aces and tens earn 10, kings and queens 5, jacks and nines zero. Last trick earns another 10. The 12 tricks distribute exactly 250. One trick, even a zero-point trick, saves the partnership's meld. A team taking no tricks loses its own meld. Defenders score independently. All tricks are played.

## Training limit

Resolve hand 64 before applying the cutoff. There is no penalty for consecutive missed bids. Ordinary wins and losses earn +1 and −1. At timeout Echo awards +0.10 to the leader, −1 to the trailing team and zero for a tie. A timeout counts separately from an outright win on the dashboard. The trainer’s win share gives each team half credit for a timeout.
