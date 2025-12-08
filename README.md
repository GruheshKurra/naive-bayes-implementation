# Naive Bayes: Technical Explainer

## 1. What is Naive Bayes?

Naive Bayes is a **probabilistic classifier** that predicts the class of a sample by calculating which class is most probable given the observed features.

**Simple Steps:**

1. Calculate the probability of each class (prior)
2. Calculate the probability of seeing each feature value given each class (likelihood)
3. Multiply prior × likelihood for each class
4. Pick the class with highest probability

**"Naive" means:** We assume all features are independent given the class. This simplifies calculations but isn't always true in reality.

---

## 2. Mathematical Foundation

### Bayes' Theorem

$$P(\text{class} | \text{features}) = \frac{P(\text{features} | \text{class}) \times P(\text{class})}{P(\text{features})}$$

**Symbol definitions:**

- $P(\text{class} | \text{features})$ = **Posterior**: Probability of class given features
- $P(\text{features} | \text{class})$ = **Likelihood**: Probability of features given class
- $P(\text{class})$ = **Prior**: Base probability of class
- $P(\text{features})$ = **Evidence**: Total probability of features (constant for all classes)

### Naive Bayes Simplification

With independence assumption for features $x_1, x_2, ..., x_n$:

$$P(\text{class} | x_1, ..., x_n) \propto P(\text{class}) \times \prod_{i=1}^{n} P(x_i | \text{class})$$

We can ignore the denominator $P(\text{features})$ since it's the same for all classes.

### Gaussian Naive Bayes

For continuous features, assume normal distribution:

$$P(x_i | \text{class}) = \frac{1}{\sqrt{2\pi\sigma^2}} \exp\left(-\frac{(x_i - \mu)^2}{2\sigma^2}\right)$$

**Symbol definitions:**

- $\mu$ = mean of feature $i$ for the class
- $\sigma^2$ = variance of feature $i$ for the class
- $x_i$ = observed value of feature $i$

### Log Space Calculation (Prevents Underflow)

$$\log P(\text{class} | \text{features}) = \log P(\text{class}) + \sum_{i=1}^{n} \log P(x_i | \text{class})$$

---

## 3. Code Walkthrough

### Gaussian Naive Bayes Class

```python
class GaussianNaiveBayes:
    def __init__(self):
        self.mean = {}      # μ for each class and feature
        self.variance = {}  # σ² for each class and feature
        self.priors = {}    # P(class)
```

**Training (fit method):**

```python
def fit(self, X, y):
    for c in classes:
        X_c = X[y == c]  # Get samples for class c
        self.mean[c] = X_c.mean(axis=0)      # Calculate μ
        self.variance[c] = X_c.var(axis=0)   # Calculate σ²
        self.priors[c] = len(X_c) / len(X)   # Calculate P(class)
```

**Likelihood calculation (Gaussian PDF):**

```python
def _calculate_likelihood(self, x, mean, variance):
    eps = 1e-6
    exponent = np.exp(-((x - mean) ** 2) / (2 * variance + eps))
    return (1 / np.sqrt(2 * np.pi * variance + eps)) * exponent
```

**Prediction:**

```python
def predict(self, X):
    for x in X:
        posteriors = {}
        for c in classes:
            # Log prior + sum of log likelihoods
            posteriors[c] = log(P(c)) + sum(log(P(x_i | c)))
        # Pick class with highest posterior
        prediction = max(posteriors, key=posteriors.get)
```

### Multinomial Naive Bayes (for text/counts)

Uses Laplace smoothing to handle zero counts:

$$P(x_i | \text{class}) = \frac{\text{count}(x_i, \text{class}) + \alpha}{\text{total counts in class} + \alpha \times \text{num features}}$$

**Symbol definitions:**

- $\alpha$ = smoothing parameter (usually 1.0)
- $\text{count}(x_i, \text{class})$ = number of times feature $i$ appears in class

---

## 4. Worked Examples

### Example 1: Gaussian Naive Bayes (Binary Classification)

**Problem:** Classify emails as spam (class 1) or ham (class 0) based on two features:

- $x_1$ = number of exclamation marks
- $x_2$ = email length (in words)

**Training Data:**

| Email | $x_1$ (exclamation marks) | $x_2$ (length) | Class |
|-------|---------------------------|----------------|-------|
| 1     | 5     | 20    | 1 (spam) |
| 2     | 3     | 15    | 1 (spam) |
| 3     | 0     | 50    | 0 (ham) |
| 4     | 1     | 45    | 0 (ham) |

**Step 1: Calculate statistics for each class**

For **Class 0 (ham)** - emails 3 and 4:

*Mean calculation:*

- $\mu_{0,x_1} = \frac{0 + 1}{2} = 0.5$ exclamation marks
- $\mu_{0,x_2} = \frac{50 + 45}{2} = 47.5$ words

*Variance calculation:*

- $\sigma^2_{0,x_1} = \frac{(0-0.5)^2 + (1-0.5)^2}{2} = \frac{0.25 + 0.25}{2} = 0.25$
- $\sigma^2_{0,x_2} = \frac{(50-47.5)^2 + (45-47.5)^2}{2} = \frac{6.25 + 6.25}{2} = 6.25$

*Prior probability:*

- $P(\text{ham}) = \frac{2 \text{ ham emails}}{4 \text{ total emails}} = 0.5$

**Summary for Class 0:** $\mu_0 = [0.5, 47.5]$, $\sigma^2_0 = [0.25, 6.25]$, $P(\text{ham}) = 0.5$

---

For **Class 1 (spam)** - emails 1 and 2:

*Mean calculation:*

- $\mu_{1,x_1} = \frac{5 + 3}{2} = 4$ exclamation marks
- $\mu_{1,x_2} = \frac{20 + 15}{2} = 17.5$ words

*Variance calculation:*

- $\sigma^2_{1,x_1} = \frac{(5-4)^2 + (3-4)^2}{2} = \frac{1 + 1}{2} = 1$
- $\sigma^2_{1,x_2} = \frac{(20-17.5)^2 + (15-17.5)^2}{2} = \frac{6.25 + 6.25}{2} = 6.25$

*Prior probability:*

- $P(\text{spam}) = \frac{2 \text{ spam emails}}{4 \text{ total emails}} = 0.5$

**Summary for Class 1:** $\mu_1 = [4, 17.5]$, $\sigma^2_1 = [1, 6.25]$, $P(\text{spam}) = 0.5$

**Step 2: Predict for new email with features $x = [2, 30]$**

*We need to calculate:* $P(\text{class} | x) \propto P(\text{class}) \times P(x_1 | \text{class}) \times P(x_2 | \text{class})$

---

**Calculate likelihood for Class 0 (ham):**

*For feature $x_1 = 2$ exclamation marks:*

Using the Gaussian PDF formula with $\mu = 0.5$, $\sigma^2 = 0.25$:

$$P(x_1=2 | \text{ham}) = \frac{1}{\sqrt{2\pi \times 0.25}} \exp\left(-\frac{(2-0.5)^2}{2 \times 0.25}\right)$$

Breaking down the calculation:

- Numerator in exponent: $(2 - 0.5)^2 = 1.5^2 = 2.25$
- Denominator in exponent: $2 \times 0.25 = 0.5$
- Exponent: $-\frac{2.25}{0.5} = -4.5$
- $\exp(-4.5) = 0.0111$
- Normalizing constant: $\frac{1}{\sqrt{2\pi \times 0.25}} = \frac{1}{\sqrt{1.571}} = \frac{1}{1.253} = 0.798$
- **Result:** $0.798 \times 0.0111 = 0.00886$

*For feature $x_2 = 30$ words:*

Using $\mu = 47.5$, $\sigma^2 = 6.25$:

$$P(x_2=30 | \text{ham}) = \frac{1}{\sqrt{2\pi \times 6.25}} \exp\left(-\frac{(30-47.5)^2}{2 \times 6.25}\right)$$

Breaking down:

- Numerator: $(30 - 47.5)^2 = (-17.5)^2 = 306.25$
- Denominator: $2 \times 6.25 = 12.5$
- Exponent: $-\frac{306.25}{12.5} = -24.5$
- $\exp(-24.5) = 2.14 \times 10^{-11}$ (extremely small!)
- Normalizing constant: $\frac{1}{\sqrt{39.27}} = 0.159$
- **Result:** $0.159 \times 2.14 \times 10^{-11} = 3.41 \times 10^{-12}$

*Why so small?* Because 30 words is very far from ham's typical length of ~47.5 words!

**Log posterior for ham:**
$$\log P(\text{ham} | x) = \log(0.5) + \log(0.00886) + \log(3.41 \times 10^{-12})$$
$$= -0.693 + (-4.726) + (-26.402) = -31.821$$

---

**Calculate likelihood for Class 1 (spam):**

*For feature $x_1 = 2$ exclamation marks:*

Using $\mu = 4$, $\sigma^2 = 1$:

$$P(x_1=2 | \text{spam}) = \frac{1}{\sqrt{2\pi \times 1}} \exp\left(-\frac{(2-4)^2}{2 \times 1}\right)$$

BMessage 1:* "Win free money!" → contains "free" once, "money" once
*Message 2:* "Free offer!" → contains "free" once
*Message 3:* "Meeting at lunch" → contains "meeting" once, "lunch" once

---

**Step 1: Count features per class**

For **Class 0 (ham)** - only message 3:

*Raw counts for each word:*

- "free": 0 times
- "money": 0 times
- "meeting": 1 time
- "lunch": 1 timeLaplace smoothing (α=1)**

*Why smoothing?* Without it, if a word never appeared in a class, its probability would be 0, making the entire posterior 0 (since we multiply probabilities). Smoothing adds a "pseudo-count" to prevent this.

**Formula:** $P(\text{word} | \text{class}) = \frac{\text{count}(\text{word in class}) + \alpha}{\text{total words in class} + \alpha \times \text{vocabulary size}}$

---

For **Class 0 (ham):**

Parameters: total words = 2, vocabulary size = 4, α = 1

$$P(\text{"free"} | \text{ham}) = \frac{0 + 1}{2 + 1 \times 4} = \frac{1}{6} = 0.167$$

*Interpretation:* "free" never appeared in ham, but smoothing gives it a small non-zero probability.

$$P(\text{"money"} | \text{ham}) = \frac{0 + 1}{6} = \frac{1}{6} = 0.167$$

$$P(\text{"meeting"} | \text{ham}) = \frac{1 + 1}{6} = \frac{2}{6} = 0.333$$

*Interpretation:* "meeting" appeared once and gets a higher probability (double the unseen words).

$$P(\text{"lunch"} | \text{ham}) = \frac{1 + 1}{6} = \frac{2}{6} = 0.333$$

**Note:** "meeting" and "lunch" are most indicative of ham messages!

---

For **Class 1 (spam):**

Parameters: total words = 3, vocabulary size = 4, α = 1

$$P(\text{"free"} | \text{spam}) = \frac{2 + 1}{3 + 1 \times 4} = \frac{3}{7} = 0.429$$

*Interpretation:* "free" appeared twice out of 3 total words - very strong indicator of spam!

$$P(\text{"money"} | \text{spam}) = \frac{1 + 1}{7} = \frac{2}{7} = 0.286$$

*Interpretation:* "money" appeared once - also indicates spam.

$$P(\text{"meeting"} | \text{spam}) = \frac{0 + 1}{7} = \frac{1}{7} = 0.143$$

*Interpretation:* Never seen in spam, gets minimal smoothed probability.

$$P(\text{"lunch"} | \text{spam}) = \frac{0 + 1}{7} = \frac{1}{7} = 0.143$$

**Note:** "free" and "money" are most indicative of spam messages!

- **Total words in spam class:** $2 + 1 + 0 + 0 = 3$

*Prior probability:*

- $P(\text{spam}) = \frac{2 \text{ spam messages}}{3 \text{ total messages}}}) = \frac{1}{\sqrt{2\pi \times 6.25}} \exp\left(-\frac{(30-17.5)^2}{2 \times 6.25}\right)$$

Breaking down:

- Numerator: $(30 - 17.5)^2 = (12.5)^2 = 156.25$
- Denominator: $2 \times 6.25 = 12.5$
- Exponent: $-\frac{156.25}{12.5} = -12.5$
- $\exp(-12.5) = 3.73 \times 10^{-6}$
- Normalizing constant: $0.159$
- **Result:** $0.159 \times 3.73 \times 10^{-6} = 5.93 \times 10^{-7}$

*Still small, but much larger than ham's likelihood!* 30 words is closer to spam's typical 17.5 words.

**Log posterior for spam:**
$$\log P(\text{spam} | x) = \log(0.5) + \log(0.0539) + \log(5.93 \times 10^{-7})$$
$$= -0.693 + (-2.920) + (-14.338) = -17.951$$

---

**Step 3: Make prediction - pick class with highest log posterior**

Comparing the log posteriors:
$$\log P(\text{spam} | x) = -17.951 > -31.821 = → "free money"**

*Word counts in new message:*
- "free": 1 occurrence
- "money": 1 occurrence
- "meeting": 0 occurrences
- "lunch": 0 occurrences

*Formula:* For multinomial NB, we only multiply probabilities for words that appear (count > 0)

---

**Calculate log posterior for Class 0 (ham):**

Starting with the prior:
$$\log P(\text{ham}) = \log(0.333) = -1.099$$

Add log likelihood for "free" (appears 1 time):
$$1 \times \log P(\text{"free"} | \text{ham}) = 1 \times \log(0.167) = -1.792$$

Add log likelihood for "money" (appears 1 time):
$$1 \times \log P(\text{"money"} | \text{ham}) = 1 \times \log(0.167) = -1.792$$

We skip "meeting" and "lunch" since they don't appear (count = 0).

**Total log posterior:**
$$\log P(\text{ham} | x) = -1.099 + (-1.792) + (-1.792) = -4.683$$

---

**Calculate log posterior for Class 1 (spam):**

Starting with the prior:
$$\log P(\text{spam}) = \log(0.667) = -0.405$$

Add log likelihood for "free" (appears 1 time):
$$1 \times \log P(\text{"free"} | \text{spam}) = 1 \times \log(0.429) = -0.847$$

Add log likelihood for "money" (appears 1 time):
$$1 \times \log P(\text{"money"} | \text{spam}) = 1 \times \log(0.286) = -1.252$$

**Total log posterior:**
$$\log P(\text{spam} | x) = -0.405 + (-0.847) + (-1.252) = -2.504$$

---

**Step 4: Make prediction - pick class with highest log posterior**

Comparing:
$$\log P(\text{spam} | x) = -2.504 > -4.683 = \log P(\text{ham} | x)$$

**Prediction: SPAM ✓**

**Why spam wins:**
1. Higher prior: 67% of training messages were spam vs. 33% ham
2. "free" is much more common in spam (42.9%) than ham (16.7%)
3. "money" is much more common in spam (28.6%) than ham (16.7%)

Both words strongly indicate spam, making the classification confident!
**Vocabulary:** ["free", "money", "meeting", "lunch"]

**Training Data:**

| Message | "free" | "money" | "meeting" | "lunch" | Class |
|---------|--------|---------|-----------|---------|-------|
| 1       | 1      | 1       | 0         | 0       | 1 (spam) |
| 2       | 1      | 0       | 0         | 0       | 1 (spam) |
| 3       | 0      | 0       | 1         | 1       | 0 (ham) |

**Step 1: Count features per class (with α=1 smoothing)**

For **Class 0 (ham)**:

- Feature counts: [0, 0, 1, 1]
- Total words: 2
- $P(\text{ham}) = 1/3 = 0.333$

For **Class 1 (spam)**:

- Feature counts: [2, 1, 0, 0]
- Total words: 3
- $P(\text{spam}) = 2/3 = 0.667$

**Step 2: Calculate feature probabilities with smoothing**

For **Class 0 (ham)** (α=1, vocabulary size=4):

$$P(\text{"free"} | \text{ham}) = \frac{0 + 1}{2 + 1 \times 4} = \frac{1}{6} = 0.167$$
$$P(\text{"money"} | \text{ham}) = \frac{0 + 1}{6} = 0.167$$
$$P(\text{"meeting"} | \text{ham}) = \frac{1 + 1}{6} = \frac{2}{6} = 0.333$$
$$P(\text{"lunch"} | \text{ham}) = \frac{1 + 1}{6} = 0.333$$

For **Class 1 (spam)**:

$$P(\text{"free"} | \text{spam}) = \frac{2 + 1}{3 + 1 \times 4} = \frac{3}{7} = 0.429$$
$$P(\text{"money"} | \text{spam}) = \frac{1 + 1}{7} = \frac{2}{7} = 0.286$$
$$P(\text{"meeting"} | \text{spam}) = \frac{0 + 1}{7} = 0.143$$
$$P(\text{"lunch"} | \text{spam}) = \frac{0 + 1}{7} = 0.143$$

**Step 3: Predict for new message: [1, 1, 0, 0] ("free money")**

**Log posterior for ham:**
$$\log P(\text{ham} | x) = \log(0.333) + 1 \times \log(0.167) + 1 \times \log(0.167)$$
$$= -1.099 + (-1.792) + (-1.792) = -4.683$$

**Log posterior for spam:**
$$\log P(\text{spam} | x) = \log(0.667) + 1 \times \log(0.429) + 1 \times \log(0.286)$$
$$= -0.405 + (-0.847) + (-1.252) = -2.504$$

**Prediction:**
$$-2.504 > -4.683 \Rightarrow \text{SPAM}$$ ✓

---

## 5. Training Workflow

```
INPUT: Training data (X, y)
       X = feature matrix [n_samples × n_features]
       y = class labels [n_samples]

TRAINING PHASE:
├─ For each class c:
│  ├─ Extract samples where y == c
│  ├─ Calculate statistics:
│  │  ├─ Prior: P(c) = (# samples in c) / (total samples)
│  │  ├─ Mean: μ_c = average of features for class c
│  │  └─ Variance: σ²_c = variance of features for class c
│  └─ Store: priors[c], mean[c], variance[c]

PREDICTION PHASE:
├─ For each test sample x:
│  ├─ For each class c:
│  │  ├─ Calculate log prior: log(P(c))
│  │  ├─ For each feature i:
│  │  │  └─ Calculate log likelihood: log(P(x_i | c))
│  │  └─ Sum: log_posterior[c] = log(P(c)) + Σ log(P(x_i | c))
│  └─ Predict: class with max log_posterior

OUTPUT: Predicted classes for test samples
```

**Key Points:**

- **No iterative optimization** (unlike neural nets or gradient descent)
- **One-pass training:** Just calculate statistics from data
- **Fast prediction:** Simple arithmetic operations
- **No hyperparameters to tune** (except smoothing α for multinomial)

---

## 6. Minimal Runnable Script

```python
import numpy as np

class SimpleGaussianNB:
    def fit(self, X, y):
        self.classes = np.unique(y)
        self.mean, self.var, self.prior = {}, {}, {}

        for c in self.classes:
            X_c = X[y == c]
            self.mean[c] = X_c.mean(axis=0)
            self.var[c] = X_c.var(axis=0)
            self.prior[c] = len(X_c) / len(X)

    def _gaussian_pdf(self, x, mean, var):
        return np.exp(-0.5 * ((x - mean) ** 2) / (var + 1e-6)) / np.sqrt(2 * np.pi * (var + 1e-6))

    def predict(self, X):
        preds = []
        for x in X:
            posts = {}
            for c in self.classes:
                prior = np.log(self.prior[c])
                likelihood = np.sum(np.log(self._gaussian_pdf(x, self.mean[c], self.var[c])))
                posts[c] = prior + likelihood
            preds.append(max(posts, key=posts.get))
        return np.array(preds)

# Example 1: Binary classification
X_train = np.array([[5, 20], [3, 15], [0, 50], [1, 45]])
y_train = np.array([1, 1, 0, 0])
X_test = np.array([[2, 30], [4, 18]])

model = SimpleGaussianNB()
model.fit(X_train, y_train)
predictions = model.predict(X_test)
print(f"Example 1 Predictions: {predictions}")  # [1 1] (spam, spam)

# Example 2: Text classification
class SimpleMultinomialNB:
    def fit(self, X, y, alpha=1.0):
        self.classes = np.unique(y)
        self.alpha = alpha
        self.feat_log_prob, self.class_log_prior = {}, {}

        for c in self.classes:
            X_c = X[y == c]
            feat_count = X_c.sum(axis=0)
            total = feat_count.sum()
            n_features = X.shape[1]
            self.feat_log_prob[c] = np.log((feat_count + alpha) / (total + alpha * n_features))
            self.class_log_prior[c] = np.log(len(X_c) / len(X))

    def predict(self, X):
        preds = []
        for x in X:
            posts = {}
            for c in self.classes:
                posts[c] = self.class_log_prior[c] + np.sum(x * self.feat_log_prob[c])
            preds.append(max(posts, key=posts.get))
        return np.array(preds)

X_train_text = np.array([[1, 1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 1]])
y_train_text = np.array([1, 1, 0])
X_test_text = np.array([[1, 1, 0, 0], [0, 0, 1, 0]])

model_text = SimpleMultinomialNB()
model_text.fit(X_train_text, y_train_text)
predictions_text = model_text.predict(X_test_text)
print(f"Example 2 Predictions: {predictions_text}")  # [1 0] (spam, ham)
```

---

## 7. Visual Results

### Gaussian Naive Bayes Decision Boundaries

![Gaussian NB](images/naive_bayes_gaussian.png)

**Left:** Decision boundaries show how Naive Bayes divides feature space. Each color region represents a class.

**Right:** Test predictions with correct (circles) and incorrect (X) classifications.

### Text Classification Feature Importance

![Text Features](images/naive_bayes_text_features.png)

Shows which words are most indicative of each class (HAM vs SPAM). Higher probability = stronger association with class.

### Effect of Laplace Smoothing

![Smoothing](images/naive_bayes_smoothing.png)

α controls handling of unseen features. α=1 is standard; higher values make model more uniform.

### Confusion Matrix

![Confusion Matrix](images/naive_bayes_confusion_matrix.png)

Rows = true labels, Columns = predictions. Diagonal = correct classifications.

---

## 8. Key Insights

### ✅ Advantages

1. **Extremely fast** - no iterative training
2. **Works with small datasets** - few parameters to estimate
3. **Handles high dimensions well** - great for text (1000s of features)
4. **Probabilistic output** - get confidence scores
5. **Online learning** - can update with new data incrementally

### ⚠️ Limitations

1. **Independence assumption** - rarely true in practice (e.g., "free" and "money" often appear together in spam)
2. **Cannot learn interactions** - treats features separately
3. **Sensitive to distribution assumptions** - Gaussian NB assumes normal distribution

### 🎯 When to Use

- **Text classification:** spam detection, sentiment analysis, document categorization
- **Real-time predictions:** need instant results
- **Baseline model:** quick first attempt before complex models
- **High-dimensional sparse data:** many features, few non-zero values

### 🔧 Practical Tips

1. **Feature scaling not needed** - probabilities calculated per feature
2. **Use log space** - prevents numerical underflow with many features
3. **Laplace smoothing essential** - handles unseen feature values
4. **Try different variants:** Gaussian (continuous), Multinomial (counts), Bernoulli (binary)

---

## 9. Comparison with Other Algorithms

| Aspect | Naive Bayes | Logistic Regression | Decision Tree |
|--------|-------------|---------------------|---------------|
| Speed | ⚡⚡⚡ Fastest | ⚡⚡ Fast | ⚡ Moderate |
| Interpretability | ⚡⚡ Good | ⚡⚡⚡ Excellent | ⚡⚡⚡ Excellent |
| Feature interactions | ❌ None | ❌ None (linear) | ✅ Yes |
| Probabilistic | ✅ Native | ✅ Native | ❌ Approximate |
| High dimensions | ✅ Excellent | ⚡⚡ Good | ❌ Poor |
| Small datasets | ✅ Works well | ⚡⚡ Needs more data | ❌ Overfits |

---

## 10. Derivation Summary

**Why multiply probabilities?**

For independent events A and B: $P(A \cap B) = P(A) \times P(B)$

**Why use logs?**

1. Prevent underflow: $0.001 \times 0.001 \times ... = $ very tiny number
2. Convert products to sums: $\log(a \times b) = \log(a) + \log(b)$
3. Faster computation: addition faster than multiplication

**Why "naive"?**

Real-world features are often dependent (e.g., in spam, "free" and "money" appear together), but we pretend they're independent to make calculations tractable.

Despite this "naive" assumption, Naive Bayes works surprisingly well in practice!

---

## Summary

Naive Bayes is your **go-to algorithm** when you need:

- Fast predictions with minimal training
- A probabilistic classifier
- A baseline to beat with fancier models
- Text classification capabilities

**Remember:** Calculate prior, multiply likelihoods, pick the highest probability class. That's it!
