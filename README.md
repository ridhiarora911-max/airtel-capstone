# airtel-capstone
Churn prediction model and customer care assistant built with Python and SQL, using synthetic data.

## How to run

```
pip install -r requirements.txt
python generate_data.py
python guards.py
python rag.py
```
## E-2

When I raised the threshold from 0.15 to 0.30, wrong answers went from 3 to 0 and over-refusals went from 8 to 11. Correct answers went from 21 to 19. I think this trade is worth it because the assistant eliminated all wrong answers, even though it gave two fewer correct answers and refused three more questions.

At threshold 0.30, window with k=3 gave 8 wrong answers, compared with 0 for article. I think this happens because the window-based search retrieves smaller sections of text, which may miss important context needed to answer questions correctly.

My search matches words, not meaning. If a customer uses different words from the article, the search may fail to find the relevant information. This limits the 0.70 hit rate because relevant passages can be missed when the wording of the question does not closely match the wording in the article.
