# Predicting Run vs Pass, Pre-Snap
Sahil Shah, _Data Scientist_

*_Note: The images can by clicked on to enlarge if the numbers are difficult to read._

### Introduction
The NFL is the best of the best. It's impossible to predict what is going to happen on each play 
within a game with human understanding and intuition. Each team is different, each coach is 
different, and each player is different. Machine learning can capture subtle patterns across 
formations, personnel, coaching styles, and game context that humans rarely recognize 
consistently, and offers a supplement-not a replacement to traditional football intuition.
This project aims to synthesize and amalgamate different features into a ML model and predict 
the probability of a play being either a run or a pass. 

### Data
The data was provided by the 2025 Big Data bowl competition. It consists of play and player-play 
level data from weeks 1-9 of the 2022-2023 NFL season. The variables are defined here: 
[https://www.kaggle.com/competitions/nfl-big-data-bowl-2025/data]
Many missing features were present, especially those provided from PFF. Although many other 
themes such as predicting man vs zone, player tendencies, pressure probability, route 
prediction, amongst others could have been explored, with the data that was not missing, 
predicting run vs pass seemed like the best course. Additionally, no tracking data was available 
or used for the purposes of this project.

### Exploratory Data Analysis

1. Unpredictability as a function of Entropy
  - With basic charting, we can visualize team general unpredictability of either run vs 
pass. The graph below shows unpredictability as a function of entropy with 1 being 
the most unpredictable and 0 being the most predictable.
  - We can see that ARI, LAC, and BUF are the most relative predictable teams 
compared to the rest. On the other hand, SF, CLE, and WAS are the most 
unpredictable. The next images dive deeper into down and distance as they are 
widely considered to some be the most impactful features in predicting run vs pass.

<p align="center">
    <img src="https://github.com/user-attachments/assets/79722ed3-0145-4967-ab5a-a2f626ceed5b" width="975" height="416>
</p>

2. Most Predictable Teams(LAC, TB, NYJ)
  - The heatmaps below allow us to visualize teams' tendencies by down and distance. Each 
correspond to LAC, TB, and NYJ respectively.
  - We can see that LAC is extremely pass heavy, with a 100% pass rate, on 3rd & 4th down 
with 4 yards to go and longer.
  - Additionally, we can see TB have a similar pattern. Granted they had Tom Brady during 
this year and are very likely to pass, we can see a pass heavy tendency on 2nd and 10 and 
3rd down and > 4 yards.
  - Lastly, NYJ follows similar patterns.
 
<p align="center">
    <img width="2496" height="449" alt="image" src="https://github.com/user-attachments/assets/f03c6f00-6e26-43b4-8c8e-695a2c603099" />
</p>

3. Most Unpredictable Teams(SF, CLE, WAS)
The heatmaps below correspond the most unpredictable teams: SF, CLE, WAS
  - We can see that all 3 teams have a lower pass rate on second and third down, with more variance in play calling and potentially a harder time passing the ball.

<p align="center">
    <img width="2496" height="449" alt="image" src="https://github.com/user-attachments/assets/c9dcd336-6fbd-4dc1-846f-7edd2fab56c0" />
</p>

### Model Architecture and Model Selection
Initially, a baseline Logistic Regression Model was fit to understand the limitations behind the 
model, interpret model coefficients for feature importance, and check for multicollinearity. For 
the final model, a LightGBM architecture was used as it tends to outperform most linear and 
tree based models.

1. Training Data: The data to be used for training was taken from weeks 1-9 of the 2022 season. 
Firstly, additional features related to personnel groupings, down and distance, and other highly 
predictive features were engineered.

2. Model Training: Next, the data was randomly split 80/20 
into training and test sets resulting in about 13k training samples and 3k testing samples. Lastly, 
the data was fed into LightGBM model to predict run or pass. The model was engineered to 
prevent overfitting.

3. Results: The model reaches an auc of 88%. Considering no data related to 
player tracking, individual offensive, and defensive player tendencies were used, this model 
seems to be doing an excellent job of predicting run vs. pass.

<p align="center">
    <img src="https://github.com/user-attachments/assets/ca5b5f29-f1b2-4382-a238-19ea132dbfe8" width="788" height="800">
</p>

### Model Performance

Feature Importance:

Assessing the feature importance in prediction probability is a core part of designing an ML 
model as it allows for us to understand how the model makes predictions, how teams playcall 
within the context of the game which might not be apparent to the average observer, as well as 
where teams could look to capitalize on playcalling if they aren't already. The features selected 
as the most important were:

1. offenseFormation_WoE:

Offensive formation (shotgun, empty, etc) is universally the strongest driver — but teams differ 
a LOT. Every team has high importance for offenseFormation_WoE, but the spread is wide 
(≈0.65 to 0.85). All models rely heavily on formation tendencies. Some teams’ formations are much more predictive of play type (e.g., TEN, LAR, CLE at the top). 
Others have less predictive formations (IND, WAS at the low end), indicating more balanced or 
unpredictable formation usage. Teams with predictable formation tendencies give away play 
type much more clearly.

2. Down:
   
Down also matters consistently, but again varies by team. Most teams have down importance in 
the 0.33–0.40 range, but a few spike (e.g., PIT, WAS). High-down-importance teams likely have predictable sequencing (e.g., certain teams pass 
nearly always on 3rd and long). Down-and-distance behavior is much more informative for some 
offenses than others.

3. yardsToGo:
   
Distance to first down has moderate importance but is not equally predictive across teams. 
Teams like TB, PHI, DEN show higher importance, while others cluster lower (MIN, NO, NE).
Some offenses play very differently depending on yards-to-go (e.g., run-heavy on short yardage, 
predictable long-yardage passing), while others have a more balanced approach resulting from 
a good run game that weakens yards-to-go predictiveness.

4. pff_passCoverage_WoE:
   
Defensive coverage (Cover 2, Cover 1, etc.) importance reveals which teams react more to 
defensive looks. Teams like LV, MIN, CIN show high importance (≈0.17–0.20), while CAR, BAL, 
CHI are lower (≈0.12–0.13). Certain offenses adjust playcalling dramatically based on the defensive shell, while others stick 
to their game plan regardless of coverage look.

5. receiverAlignment_WoE:

Receiver alignment (2x2, 2x1, etc.) importance shows which teams’ WR alignment gives away 
intent. LAR, BAL, ARI show high predictive alignment importance, while teams like IND, SEA, NE 
are lower. Some offenses have highly tell-tale WR pre-snap alignment (e.g., stacked sets before screens, 
condensed splits before runs), while others vary alignment without giving much away.

<p align="center">
<img width="3166" height="711" alt="image" src="https://github.com/user-attachments/assets/e9131a63-833e-4b84-bbcb-993722ef06a3" />
</p>

Feature Simulation:

A simulation was performed in order to understand how varying values of these 5 important 
feature would affect pass probability. The simulation varied the values of these features within 
the true valid value range and calculated the average absolute delta (the change in magnitude of 
pass prediction probability). The chart below shows the mean_abs_delta for the top 10 most 
predictive features

1. offenseFormation_WoE has the highest delta (0.236815), meaning that changing the 
offensive formation category results in the largest average change (about 23.7 percentage 
points) in the model's predicted probability of a dropback.

2. endzone_bucket_WoE (whether team within 5 yards, 10 yards, 20+ yards of the endzone), has the lowest delta (0.002248), 
meaning the model's prediction changes very little, on average, when this feature's value 
changes.

<p align="center">
    <img src="https://github.com/user-attachments/assets/d489ff9c-ffce-4920-a67f-233eb121255a" width="965" height="868">
</p>

### Conclusion
The goal of this project was to build a model capable of predicting whether an NFL offense will 
call a run or pass on a given play using contextual, alignment, personnel, and team-specific 
features. The final model achieved strong performance, with an AUC of 88%, outperforming 
simple baselines such as league-average pass rate.

Feature importance analysis showed that offensive formation, defensive coverage, down, 
distance, and receiver alignment were among the strongest predictors of play type. These 
variables captured both structural elements of the offense and hidden tendencies learned 
through encodings of historical behavior.

The NFL is a league of razor-thin margins where tendencies are deliberately concealed. While no 
model can perfectly predict play-calling, machine learning can capture subtle patterns across 
formations, personnel, coaching styles, and game context that humans rarely recognize 
consistently. By combining thousands of plays and engineered features, this model offers a 
data-driven perspective on offensive strategy that complements—rather than replaces—
traditional football intuition.
