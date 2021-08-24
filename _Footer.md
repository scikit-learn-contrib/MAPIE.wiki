# Title 1: Uncertainties are back in machine learning ! 
# Title 2: Easily estimate the uncertainties of your machine learning model with MAPIE
# Title 3: MAPIE: a Model Agnostic Prediction Interval Estimator

After 25 years of success stories, modern machine learning (ML) is still at odds with the notion of uncertainty. Confidence intervals are not trendy and almost inexistant from top open-source libraries dedicated to machine learning. From a business point of view however, the very notion of uncertainty is deeply rooted in risk management, and is a must-have for any reliable Artificial Intelligence (AI) in production. In this article, we present MAPIE, an open-source package re-introducing the notion of uncertainty in AI, backed by a model-agnostic and user-friendly open-source implementation.

## AI predictions are always uncertain

Machine learning models use historical data to make their predictions. By essence, the predictions of machine learning models are always uncertain because data are imperfect both in terms of *quality* and *quantity*. The uncertainties associated with AI model predictions can therefore be decomposed into two main types: the *aleatoric* and *epistemic* uncertainties, due to the data quality and data quantity, respectively. 

**Aleatoric uncertainty.**
First, historical data are always noisy. The noise can for example be due to the limited precision of captors used to measure the physical measurements of industrial machines. It can also be due to the unavoidable error made by humans in the labelling process on images, which can be complex for sensitive domains like medical imagery. 

**Epistemic uncertainty.**
Second, acquired data used to train our model are always limited and cannot perfectly capture the whole and complex true distribution found in life. The incomplete distribution will induce uncertainties in the model parameters that will be propagated to the model predictions. For instance, let's say you want to predict the hourly temperature in your garden for tomorrow based on the temperature your have read on your thermometer over the past week. However, you have not been able to read the temperature between midnight and 8am as you were sleeping. The predictions estimated by your AI model will therefore capture this uncertainty : it will be more uncertain during the night than during the day, simply because of the lack of data during nighttime !


## The need for uncertainties in AI

AI models need to associate uncertainties to their predictions mainly for three reasons. First, to reassure the public in the decisions taken by AI algorithms. Second, to better identify the limits of the AI models in production deployed by the companies. Third, to give a strong and useful indicator to the business in their decision making and risk management.

Estimating uncertainties associated with AI predictions is already mandatory in sensitive domains like autonomous driving or medical imagery where decisions made by or based on AI have a direct impact on human life. Quantifying uncertainties will also be soon mandatory in other domains too as the notions of model accuracy and robustness play a central role in the proposal of the European Parliament and the Council on the Regulation of Artificial Intelligence available [here](https://eur-lex.europa.eu/legal-content/EN/TXT/?qid=1623335154975&uri=CELEX%3A52021PC0206). We can for instance quote Section 3.3 of this proposal : "The requirements will concern data, documentation and traceability, provision of information and transparency, human oversight and **robustness and accuracy** and would be mandatory for high-risk AI systems.". Estimating the uncertainties of AI models is therefore becoming a regulatory issue for all companies dealing with high-risk AI systems, whatever their line of business. Besides high-risks sectors, all AIs can leverage uncertainty quantification by building trust and support change management.


## Why we developed MAPIE

A variety of methods aiming at quantifying the uncertainties has been developed over the past decades. We can distinguish them mainly into four categories: quantile regression, data perturbation, model perturbation, and Bayesian inference.

![list_methods.png](https://github.com/scikit-learn-contrib/MAPIE/blob/master/doc/images/list_methods.png?raw=true)

The Table lists the main features of a selection of methods by emphasizing their advantages and drawbacks. On the first hand, simple methods like quantile regression can be easily used to estimate uncertainties with any type of models, but do not come with theoretical guarantees. On the other hand, sophisticated techniques like Bayesian inference make it possible to capture the different types of uncertainties and are backed with robust mathematical frameworks, but are usually model specific, computationally heavy, and require deep analysis and understanding of the methods.

Robust packages that allow data scientists to readily estimate uncertainties associated with the predictions of any type of ML model were still lacking in the data science community. The scikit-learn library for instance does not provide robust and standard methods to quantify the uncertainties and only a handful of models come with uncertainty-quantification methods (like the long-standing jackknife method dating back from the 50's). 

This is why we developed MAPIE, which stands for Model Agnostic Prediction Interval Estimator. MAPIE allows you to easily estimate uncertainties using your favourite scikit-learn compatible ML model through a simple user-friendly API. The package is based on state-of-the-art uncertainty-quantification methods that come with strong theoretical guarantees. At the moment, MAPIE can be used for regression problems only but its extension to classification and other settings is under active development.


## "With MAPIE, I am certain of my uncertainties"

MAPIE is based on the resampling methods introduced in a state-of-the-art research paper by R. Foygel-Barber et al. (2021) for estimating prediction intervals for regression purposes and coming with strong guarantees. MAPIE implements no less than 8 different methods from this paper, in particular the Jackknife+ and the CV+.

The so-called Jackknife+ method is based on the construction of a set of *leave-one-out models*: each perturbed model is trained on the entire training data with one point removed. Interval predictions are then estimated from the distribution of the *leave-one-out* residuals estimated by these perturbed models.
The novelty of this elegant method is that predictions on a new test sample are no longer centered on the predictions estimated out by the base model as with the standard jackknife method but on the predictions by each perturbed model. This small and seemingly minor change triggers a major result: estimated confidence intervals are always stable and theoretically guaranteed !

![jackknife.png](https://github.com/scikit-learn-contrib/MAPIE/blob/master/doc/images/jackknife.png?raw=true)

In practice, when you aim for a confidence interval of let's say 90%, it means that you want to be 90% sure that the true value of your new observation lies within your prediction interval. Historical methods like the standard bootstrap or jackknife methods do not give you any guarantees on this claim and can suffer from high instabilities.
With this method, the theorems described by Foygel-Barber et al. guarantee that this chance is always higher than 80% and in practice very close to 90\% most of the time. In other words, it means that ~ 90\% of the target values of your new test samples will lie in the prediction intervals estimated with the Jackknife+ method. This strong stability is illustrated in the figure below.

![uncertainty_example_blog.png](https://github.com/scikit-learn-contrib/MAPIE/blob/master/doc/images/uncertainty_example_blog.png?raw=true)

However, the standard Jackknife+ method is computationally heavy as it requires to compute as many models as the number of training samples, it is therefore possible to adopt a lighter cross-validation approach, called the CV+. The CV+ method acts as a standard cross-validation: *K* perturbed models are trained, with *K* ranging typically from 5 to 10, on the entire training set with each fold removed, and the corresponding residuals are computed. As for the Jackknife+, prediction intervals are centered on the predictions performed by each *out-of-fold* model. The same stability is therefore guaranteed by the theory although the prediction intervals are usually slightly wider since each perturbed model is trained on a lower number of samples.

In the case where the cost of cross validation is too high, for instance due to a really heavy model or a huge dataset, it is still possible to estimate prediction intervals. You just need to split your training set into a training fold and a validation fold. The training fold is used for training the base model while the validation fold is used for calibrating the prediction intervals through residual estimation. The figure below describes the process.

![prefit.png](https://github.com/scikit-learn-contrib/MAPIE/blob/master/doc/images/prefit.png?raw=true)



## From a state-of-the-art research to a state-of-the-art package

We have undertaken the development of MAPIE within the framework of the SimAI R&D project in collaboration with Michelin and ENS Paris-Saclay within the financial support of the Ile-de-France region. 
The key point of this project was to develop a Python package that allowed data scientists to easily estimate uncertainties with any kind of scikit-learn-compatible model as base model. 
The package has therefore been written with state-of-the-art development standards: unit tests with a 100\% coverage, continuous integration on several environments with Github actions, thorough documentation on readthedocs, and package publication both on PyPi and conda.


## MAPIE in practice

We illustrate now how uncertainties can be easily estimated with MAPIE, with the example of a one-dimensional dataset generated from a simple ![formula](https://render.githubusercontent.com/render/math?math=x \times \sin(x))function with a normal homoscedastic (i.e. which remains constant with x) noise. The data is given by the following figure

![1d_data.png](https://github.com/scikit-learn-contrib/MAPIE/blob/master/doc/images/1d_data.png?raw=true)

As previously mentioned, MAPIE can be used with any kind of sklearn-compatible regressor. Here, we compare the prediction intervals estimated by the CV+ method using three models:

- a simple polynomial function defined with scikit-learn.

```python
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline

polyn_model = Pipeline(
    [
        ("poly", PolynomialFeatures(degree=degree_polyn)),
        ("linear", LinearRegression(fit_intercept=False))
    ]
)
```

- a ``XGBRegressor`` model, based on the famous parallel tree boosting algorithm, coming with a scikit-learn API.

```python
from xgboost import XGBRegressor

xgb_model = XGBRegressor(
    max_depth=2,
    n_estimators=100,
    tree_method="hist"
    learning_rate=0.1
)
```


- a simple neural network, here a Multilayer Perceptron with three dense layers, defined with Tensorflow-Keras and made compatible using a ``KerasRegressor`` wrapper.

```python
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense
from scikeras.wrappers import KerasRegressor

def mlp():
    """
    Two-layer MLP model
    """
    model = Sequential([
        Dense(units=20, input_shape=(1,), activation="relu"),
        Dense(units=20, activation="relu"),
        Dense(units=1)
    ])
    model.compile(loss="mean_squared_error", optimizer="adam")
    return model
	
mlp_model = KerasRegressor(
    build_fn=mlp,
    epochs=500
)
```

Let’s now use MAPIE to estimate the prediction intervals using the CV+ method and compare their prediction intervals. To this aim, the ``MapieRegressor`` object can be used like any scikit-learn regressor with the standard ``fit`` and ``predict`` sequential process. We just need to define the base model, the method, and the number of folds for estimating the residuals when initializing the object. We then fit our regressor on a training data and estimate the predictions and prediction intervals on a test set. Here, we set an alpha value of 0.05 in order to achieve a 95% confidence for our prediction intervals. The prediction interval’s lower and upper bounds are saved in a separate numpy array. 


```python
from mapie.estimators import MapieRegressor
models = [polyn_model, xgb_model, mlp_model]
model_names = ["polyn", "xgb", "mlp"]
y_pred, y_pis = {}, {}
for name, model in zip(model_names, models):
    mapie = MapieRegressor(model, method="plus", cv=5, ensemble=True)
    mapie.fit(X_train, y_train)
    y_pred[name], y_pis[name] = mapie.predict(X_test, alpha=0.05)
```

The following figure compares the prediction intervals estimated by MAPIE (given by the blue areas) with the true confidence intervals used to generate the noise of our data (given by the dashed curves).

![mapie_predictions.png](https://github.com/scikit-learn-contrib/MAPIE/blob/master/doc/images/mapie_predictions.png?raw=true)

It can be seen that the prediction intervals estimated with MAPIE are indeed very close to the true confidence intervals. In fact, the *effective* coverage score, namely the number of test samples whose true values lie in the prediction intervals, is 97\% for a target coverage score of 95\%. 

This example illustrates the use of MAPIE on a very simple case. We can of course apply MAPIE on much more sophisticated regression tasks, and we invite you to checkout the gallery example of the [MAPIE documentation](https://mapie.readthedocs.io/en/latest/) if you want to explore other problems.


## Key milestones and takeaways

We have undertaken MAPIE, an open-source package written in Python that allows you to estimate prediction intervals with any kind of machine learning model, with a two-fold objective. First, MAPIE is fully compatible with scikit-learn and, as such, can be applied to any model coming with a scikit-learn API. Second, MAPIE uses state-of-the-art resampling uncertainty quantification methods allowing you to get strong theoretical guarantees for your prediction intervals.

MAPIE can be easily installed via pip or conda and is now part of the scikit-learn ecosystem as a scikit-learn-contrib project. We presented MAPIE at a ICML workshop focusing on [distribution-free-uncertainty-quantification](https://sites.google.com/berkeley.edu/dfuq21/). 

At the moment, MAPIE can only be used on single-output regression problems. But MAPIE is just at the beginning of its journey ! We are actively working on extending MAPIE to other settings, such as classification, or time-series problems. The Table below lists the active and foreseen projects.

![mapie_roadmap.png](https://github.com/scikit-learn-contrib/MAPIE/blob/master/doc/images/mapie_roadmap.png?raw=true)