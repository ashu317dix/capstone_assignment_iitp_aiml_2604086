# Text report (Part C)

Every number is printed by `python -m src.text_report`.

## C1 Text cleaning

`clean_text` lowercases and removes links, mentions, hashtags, order numbers, punctuation and digits. `preprocess` also drops scikit-learn's English stop words and applies Porter stemming.

| original                                                                                                           | clean_text                                                                                      | preprocess                            |
|:-------------------------------------------------------------------------------------------------------------------|:------------------------------------------------------------------------------------------------|:--------------------------------------|
| I was promised a refund but nothing has come back to my account, very disappointed!!!                              | i was promised a refund but nothing has come back to my account very disappointed               | promis refund come account disappoint |
| incomplete order delivered, the raita is absent https://help.example.com/t/6474                                    | incomplete order delivered the raita is absent                                                  | incomplet order deliv raita absent    |
| Cannot log in, the otp never arrives on my phone!!!                                                                | cannot log in the otp never arrives on my phone                                                 | log otp arriv phone                   |
| cancelled my order last week and the money has not returned, please help https://help.example.com/t/5162           | cancelled my order last week and the money has not returned please help                         | cancel order week money return help   |
| how many more days will the refund take to reflect, also why is my dinner so delayed, please help order #ORD003456 | how many more days will the refund take to reflect also why is my dinner so delayed please help | day refund reflect dinner delay help  |

### Stemming versus lemmatization

| word     | Porter stem (chosen)   | WordNet lemma (as verb)   |
|:---------|:-----------------------|:--------------------------|
| arrived  | arriv                  | arrive                    |
| arrives  | arriv                  | arrive                    |
| burnt    | burnt                  | burn                      |
| charged  | charg                  | charge                    |
| circling | circl                  | circle                    |
| declined | declin                 | decline                   |

**Choice:** We chose stemming. For routing we only need words with the same meaning in the same bucket, and stemming merges 'delayed', 'delays' and 'delay' without knowing the part of speech, is fast, and needs no dictionary download; its odd-looking stems like 'charg' don't matter because only the classifier reads them.

## C2 Bag of Words and TF-IDF

Vocabulary: 170 stemmed terms.

|              | shape      |   zero cells % |
|:-------------|:-----------|---------------:|
| Bag of Words | (900, 170) |          96.13 |
| TF-IDF       | (900, 170) |          96.13 |

### Manual TF-IDF: ticket 0, term `refund`

Original: "I was promised a refund but nothing has come back to my account, very disappointed!!!"

Tokens (5): `['promis', 'refund', 'come', 'account', 'disappoint']`

- TF = 1 / 5 = 0.200000
- IDF = ln(900 / 129) = 1.942582
- TF-IDF = 0.200000 x 1.942582 = 0.388516 (tfidf_manual: 0.388516)

| term       |   tfidf_manual |
|:-----------|---------------:|
| come       |       0.716704 |
| promis     |       0.562682 |
| account    |       0.522548 |
| disappoint |       0.507943 |
| refund     |       0.388516 |

## C3 Class balance

| category              |   tickets |
|:----------------------|----------:|
| refund_status         |       150 |
| wrong_or_missing_item |       150 |
| payment_failure       |       150 |
| late_delivery         |       150 |
| app_or_account        |       150 |
| food_quality          |       150 |

All six categories have 150 tickets, so the classes are balanced and macro-F1 is a fair summary.

## C4 Classifier 1: TF-IDF + logistic regression

80/20 split stratified on category, random_state=42 (720 train, 180 test, 30 per class). TF-IDF is fitted inside the pipeline on training tickets only.

|                       |   precision |   recall |   f1-score |   support |
|:----------------------|------------:|---------:|-----------:|----------:|
| late_delivery         |      0.9355 |   0.9667 |     0.9508 |   30.0000 |
| wrong_or_missing_item |      0.9355 |   0.9667 |     0.9508 |   30.0000 |
| payment_failure       |      0.9375 |   1.0000 |     0.9677 |   30.0000 |
| refund_status         |      1.0000 |   0.9000 |     0.9474 |   30.0000 |
| food_quality          |      1.0000 |   0.9333 |     0.9655 |   30.0000 |
| app_or_account        |      0.9032 |   0.9333 |     0.9180 |   30.0000 |

**Macro-F1: 0.9500**

|                            |   pred late_delivery |   pred wrong_or_missing_item |   pred payment_failure |   pred refund_status |   pred food_quality |   pred app_or_account |
|:---------------------------|---------------------:|-----------------------------:|-----------------------:|---------------------:|--------------------:|----------------------:|
| true late_delivery         |                   29 |                            0 |                      0 |                    0 |                   0 |                     1 |
| true wrong_or_missing_item |                    1 |                           29 |                      0 |                    0 |                   0 |                     0 |
| true payment_failure       |                    0 |                            0 |                     30 |                    0 |                   0 |                     0 |
| true refund_status         |                    0 |                            1 |                      1 |                   27 |                   0 |                     1 |
| true food_quality          |                    0 |                            1 |                      0 |                    0 |                  28 |                     1 |
| true app_or_account        |                    1 |                            0 |                      1 |                    0 |                   0 |                    28 |

Saved to `models/ticket_tfidf_v1.pkl`.

## C5 Classifier 2: sentence embeddings + PyTorch network

Tickets are lightly cleaned (not stemmed) and encoded with `all-MiniLM-L6-v2` into a (900, 384) matrix. Network: Linear(384, 128) -> ReLU -> Dropout(0.3) -> Linear(128, 6), CrossEntropyLoss, Adam (lr 0.001, weight decay 0.0001), 200 full-batch epochs.

**Regularization:** dropout 0.3 and weight decay 0.0001, because 720 training tickets are few for about 50,000 weights.

|    epoch |   train loss |   test loss (monitor only) |
|---------:|-------------:|---------------------------:|
|  10.0000 |       1.6846 |                     1.6690 |
|  20.0000 |       1.5118 |                     1.4898 |
|  30.0000 |       1.2876 |                     1.2630 |
|  40.0000 |       1.0431 |                     1.0096 |
|  50.0000 |       0.7956 |                     0.7651 |
|  60.0000 |       0.5899 |                     0.5622 |
|  70.0000 |       0.4416 |                     0.4143 |
|  80.0000 |       0.3440 |                     0.3145 |
|  90.0000 |       0.2751 |                     0.2485 |
| 100.0000 |       0.2255 |                     0.2040 |
| 110.0000 |       0.2037 |                     0.1731 |
| 120.0000 |       0.1745 |                     0.1509 |
| 130.0000 |       0.1511 |                     0.1344 |
| 140.0000 |       0.1422 |                     0.1219 |
| 150.0000 |       0.1217 |                     0.1120 |
| 160.0000 |       0.1056 |                     0.1038 |
| 170.0000 |       0.1027 |                     0.0972 |
| 180.0000 |       0.0978 |                     0.0916 |
| 190.0000 |       0.0835 |                     0.0869 |
| 200.0000 |       0.0789 |                     0.0829 |

Train accuracy 0.9903, test accuracy 0.9778.

|                       |   precision |   recall |   f1-score |   support |
|:----------------------|------------:|---------:|-----------:|----------:|
| late_delivery         |      1.0000 |   0.9667 |     0.9831 |   30.0000 |
| wrong_or_missing_item |      0.9677 |   1.0000 |     0.9836 |   30.0000 |
| payment_failure       |      1.0000 |   1.0000 |     1.0000 |   30.0000 |
| refund_status         |      0.9655 |   0.9333 |     0.9492 |   30.0000 |
| food_quality          |      1.0000 |   0.9667 |     0.9831 |   30.0000 |
| app_or_account        |      0.9375 |   1.0000 |     0.9677 |   30.0000 |

**Macro-F1: 0.9778**

|                            |   pred late_delivery |   pred wrong_or_missing_item |   pred payment_failure |   pred refund_status |   pred food_quality |   pred app_or_account |
|:---------------------------|---------------------:|-----------------------------:|-----------------------:|---------------------:|--------------------:|----------------------:|
| true late_delivery         |                   29 |                            0 |                      0 |                    0 |                   0 |                     1 |
| true wrong_or_missing_item |                    0 |                           30 |                      0 |                    0 |                   0 |                     0 |
| true payment_failure       |                    0 |                            0 |                     30 |                    0 |                   0 |                     0 |
| true refund_status         |                    0 |                            1 |                      0 |                   28 |                   0 |                     1 |
| true food_quality          |                    0 |                            0 |                      0 |                    1 |                  29 |                     0 |
| true app_or_account        |                    0 |                            0 |                      0 |                    0 |                   0 |                    30 |

**Overfitting:** Train accuracy is 0.9903 and test accuracy 0.9778, and the final train and test losses are close (0.0789 vs 0.0829), so the network overfits only slightly; dropout and weight decay keep it from memorising the 720 training tickets.

Saved to `models/ticket_mlp_v1.pt`.

## C6 Comparison and error analysis

|                       |   TF-IDF + LR |   Embeddings + MLP |
|:----------------------|--------------:|-------------------:|
| late_delivery         |        0.9508 |             0.9831 |
| wrong_or_missing_item |        0.9508 |             0.9836 |
| payment_failure       |        0.9677 |             1.0000 |
| refund_status         |        0.9474 |             0.9492 |
| food_quality          |        0.9655 |             0.9831 |
| app_or_account        |        0.9180 |             0.9677 |
| macro-F1              |        0.9500 |             0.9778 |

| classifier       | ticket                                                                                                                                                       | true                  | predicted             | likely cause                                                                                               |
|:-----------------|:-------------------------------------------------------------------------------------------------------------------------------------------------------------|:----------------------|:----------------------|:-----------------------------------------------------------------------------------------------------------|
| Embeddings + MLP | Cancelled my order last week and the money has not returned, also they packed the wrong item and forgot the extra side, this is urgent!!!                    | refund_status         | wrong_or_missing_item | Two complaints: the refund comes first, but 'also packed the wrong item' pulls it to wrong_or_missing_item |
| Embeddings + MLP | cancelled my order last week and the money has not returned, also the app crashes every time I open the cart, thanks order #ORD000755 @support #worstservice | refund_status         | app_or_account        | Two complaints: the refund comes first, but 'also the app crashes' pulls it to app_or_account              |
| Embeddings + MLP | The food was cold and tasted stale when it arrived, also i was promised a refund but nothing has come back to my account, this is urgent!!!                  | food_quality          | refund_status         | Two complaints: the food was cold, but 'promised a refund' pulls it to refund_status                       |
| Embeddings + MLP | the delivery partner is taking forever and the tracker is stuck, also the promo code field does not load and the screen goes blank                           | late_delivery         | app_or_account        | Two complaints: the delivery is late, but 'promo code field does not load' pulls it to app_or_account      |
| TF-IDF + LR      | refund shows processed but I have not received it in my bank, also transaction declined error but balance reduced, thanks                                    | refund_status         | payment_failure       | Shared words: 'transaction declined' and 'balance reduced' are payment_failure words in a refund ticket    |
| TF-IDF + LR      | MY COLD COFFEE WAS NOT IN THE PACKAGE AT ALL, ALSO THE DELIVERY PARTNER IS TAKING FOREVER AND THE TRACKER IS STUCK order #ORD000288 @support #worstservice   | wrong_or_missing_item | late_delivery         | Shared words: 'delivery partner taking forever' and 'tracker stuck' outweigh the missing coffee            |

**Chosen for routing: Embeddings + MLP.** Its macro-F1 is clearly higher (0.9778 vs 0.9500) and it wins in five of six categories, because embeddings understand meaning rather than exact words. This choice is made on the test set, so its score is slightly optimistic.

Check: `classify_ticket("my order has not arrived and it is late")` returns `('late_delivery', 0.9853341579437256)`.
