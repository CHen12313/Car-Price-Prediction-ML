import re
import pandas as pd
import numpy as np
from datetime import datetime

from pandas.api.types import is_numeric_dtype

from sklearn.base import BaseEstimator, TransformerMixin

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.impute import SimpleImputer

from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import OrdinalEncoder

from sklearn.model_selection import train_test_split, ParameterGrid
from sklearn.model_selection import cross_val_score
from sklearn.model_selection import GridSearchCV, ShuffleSplit

from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, BaggingRegressor

from sklearn.dummy import DummyRegressor

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import joblib

import os

from joblib import Memory



df = pd.read_csv("dataset_vehicles.csv")



# data exploration

#print(df.head().to_string())

#print(df.describe(include="all"))



# Clean numeric fields
df['Price'] = df['Price'].str.replace('Rs', "").str.replace(',', "").astype(float)
df['Mileage'] = df['Mileage'].str.replace(" km", "").str.replace(",", "").astype(float)
df['Capacity'] = df['Capacity'].str.replace(" cc", "").str.replace(",", "").astype(float)



# Data exploration findings:
# I looked at the data and found that the everything in the Title column is also included in the "Brand", "Model" and "Edition" column
# The "Sub_title" column is also mostly redundant, only containing the date the post is posted, which the published_date is also covering, but in the form of a date object which is better. Therefor I will be using the published_date instead
# So I will drop the two columns, as they contain redundant data, and are hard to process.
# 27% of the rows in the "Edition" column are empty, but, since not all model has special editions, I will be filling them with most frequent and keeping these rows during preprocessing.
# There are some rows that contains no data in "Body" (10%), it is a very important for a cars price (according to ChatGPT), and it's a relatively small amount. I will try dropping them and imputing them with mode to see which works best
# I tried to find sales with a price as 0, there were none, so I will keep them as is, and will use a clipper with higher tolerance. The reason being, someone can sell really crappy cars that barely run, which will make the price extremely low, or it could be a very good car so the price goes above the roof. But something like a 100 RS  car is unlikely.
# Description seems to be containing mostly useless strings with a lot of unsupported characters. I will extract several key words out of it and make them into two new columns like "Condition", and "Urgent_sale", as they have the largest impact on the sale price.
# I noticed in the head of the data set, descriptions often mentions the condition of the car, and I think they are also an important factor to consider. I will have a function that try to extract those key words and rank the car condition (maybe damaged or accident will get a negative value, and brand new will get a high positive score). This may conflict with the condition column the data set comes with, but that one is more generalized, I will try to keep them both. And if the conversion function works well, I will drop the original condition column in favor of mine.
# URL mostly points to the same website, and I doubt trying to access them all and crawling information from them will help, so I will drop it. (Also the code probably can't finish running in 30 minutes)
# Seller_name name sometimes contains company names, so I think it is better to have a function that categorizes them into a boolean field like "company_individual". Because I think companies and individuals make different decisions when pricing their cars (or just assets in general), and a column that represents that difference would help. I will also be dropping the original Seller_name column, because it is too complicated with that much individual names, it would make little sense to the training algorithm.



def normalize(s: str) -> list[str]: #chatGPT wrote this helper function
    _junk_re  = re.compile(r'[^0-9a-zA-Z]+')
    _url_re   = re.compile(r'https?://\S+')
    _price_re = re.compile(r'\b(rs|lkr)\s*[\d,]+', re.I) 
    if not isinstance(s, str): 
        return []
    t = s.lower()
    t = _url_re.sub(' ', t)
    t = _price_re.sub(' ', t) 
    t = _junk_re.sub(' ', t)  
    t = re.sub(r'\s+', ' ', t).strip()  
    return t.split()

def urgent_flag_from_desc(description): 
    tokens = set(normalize(description))
    for token in tokens:
        if token in ('urgent','nego','negotiable'):
            return 1
    return 0

def business_flag_setter(seller_name: str):
    business_keywords_set = {
        'auto', 'motors', 'cars', 'traders', 'sales', 'dealer',
        'dealers', 'enterprises', 'enterprise', 'imports', 'mart',
        'garage', 'pvt', 'ltd', 'company', 'group'
    } # this set is written by chatGPT, it's probably seen more car selling post than I ever would in my entire life, so I think it makes sense for it to write the keywords for me.

    if not isinstance(seller_name, str):
        return 0
    
    tokens = normalize(seller_name)

    for token in tokens:
        if token in business_keywords_set:
            return 1
        else:
            continue
    return 0

def car_condition_ranker(description: str): #chatGPT wrote the two big dicts, I wrote the rest
    uni_scores = {
        # strongly positive indicators
        'facelift': 2,
        'warranty': 2,
        'service': 1,
        'records': 1,
        'showroom': 2,
        'mint': 2,
        'new': 2,
        'brandnew': 3,
        'excellent': 2,
        'superb': 2,
        'perfect': 2,
        'immaculate': 2,
        'clean': 1,
        'maintained': 2,
        'company': 1,
        'original': 1,
        'genuine': 1,
        'unregistered': 1,
        'option': 1,        # “full option”
        'luxury': 1,
        'well': 1,          # “well maintained”

        # mildly positive or neutral
        'good': 1,
        'running': 0,
        'ok': 0,
        'manual': 0,
        'automatic': 0,
        'airbag': 1,
        'abs': 1,
        'camera': 1,
        'sunroof': 1,

        # mildly negative
        'repaint': -1,
        'repaired': -1,
        'reconditioned': -1,
        'used': -1,
        'old': -1,

        # strongly negative indicators
        'accident': -2,
        'damaged': -2,
        'scratch': -1,
        'dent': -1,
        'rust': -2,
        'leak': -2,
        'engine': -1,        # often “engine repair”
        'fault': -2,
        'issue': -2,
        'problem': -2,
        'gearbox': -2,
        'replace': -2,
        'repair': -1,
        'paint': -1,         # “repaint”, “paint touch”
        'touch': -1,
        'smoke': -2,
        'oil': -1,           # “oil leak”
    }

    bi_scores = {
        # strong positives
        ('company', 'maintained'): 3,
        ('accident', 'free'): 3,
        ('first', 'owner'): 2,
        ('second', 'owner'): 1,
        ('one', 'owner'): 2,
        ('single', 'owner'): 2,
        ('lady', 'used'): 2,
        ('doctor', 'used'): 2,
        ('carefully', 'used'): 2,
        ('well', 'maintained'): 2,
        ('fully', 'loaded'): 2,
        ('full', 'option'): 2,
        ('service', 'records'): 2,
        ('recently', 'serviced'): 1,
        ('mint', 'condition'): 3,
        ('brand', 'new'): 3,
        ('showroom', 'condition'): 3,
        ('good', 'condition'): 1,
        ('excellent', 'condition'): 2,
        ('superb', 'condition'): 2,
        ('perfect', 'condition'): 2,
        ('like', 'new'): 2,
        ('urgent', 'sale'): 1,
        ('price', 'negotiable'): 1,
        ('negotiable', 'price'): 1,
        ('lease', 'transfer'): -1,
        ('accident', 'repaired'): -2,
        ('minor', 'accident'): -1,
        ('major', 'accident'): -3,
        ('engine', 'repair'): -2,
        ('gearbox', 'repair'): -2,
        ('needs', 'repair'): -2,
        ('paint', 'touch'): -1,
        ('rust', 'spots'): -1,
        ('smoke', 'issue'): -2,
        ('oil', 'leak'): -2,
        ('battery', 'weak'): -1,
        ('aircon', 'not'): -2,
        ('air', 'condition'): 0,
    }

    negators = {'no', 'not', 'without'}

    tokens = normalize(description)
    if not tokens:
        return 0
    
    total_score = 0

    for i, word in enumerate(tokens):
        score = uni_scores.get(word, None)
        if score:
            negate = any(t in negators for t in tokens[max(0, i-2):i])
            total_score += (-score if negate else score)
        
    for i in range(len(tokens) - 1): 
        pair = (tokens[i], tokens[i+1])
        score = bi_scores.get(pair, None) 
        if score:
            negate = any(t in negators for t in tokens[max(0, i-2):i])
            total_score += (-score if negate else score)
    return total_score

def car_condition_ranker_capped(description: str):
    total_score = car_condition_ranker(description)
    return max(-5, min(5, total_score)) 
    #I'm adding the cap because the score can go crazy up to 20, which I think is bad. Because if a certain description has almost all of the keywords, it would have a very high score, but since most of them mean the same thing, it wouldn't be an accurate depiction of the car
    #I could let the clipper do the capping, but that would still have a large range, so I figured I'd put it in anyway just to see what happens.

df_copy = df.copy()

df_copy = df_copy.drop(columns=['Title', 'Sub_title', 'Post_URL'])


df_copy.replace("?", pd.NA, inplace=True)


df_copy['published_date'] = pd.to_datetime(df_copy['published_date'],errors='coerce')
df_copy['listing_year'] = df_copy['published_date'].dt.year    
df_copy['car_age'] = (df_copy['listing_year'] - df_copy['Year']).clip(lower=0, upper=60) 
df_copy['seller_is_business_flag'] = df_copy['Seller_name'].apply(business_flag_setter).astype(int)    
df_copy['car_condition'] = df_copy['Description'].apply(car_condition_ranker).astype(int)   
df_copy['car_condition_capped'] = df_copy['Description'].apply(car_condition_ranker_capped).astype(int)   
df_copy['urgent_flag'] = df_copy['Description'].apply(urgent_flag_from_desc)  

print("features added")

#from pandasgui import show
#gui = show(df_copy)
















#split data set
features = ['Brand', 'Model', 'Edition', 'Year', 'Transmission', 'Fuel', 'Body', 'Location', 'Mileage', 
            'Capacity', 'Condition', 'car_condition', 'car_condition_capped', 'car_age', 'seller_is_business_flag', 'urgent_flag']

X = df_copy[features]
y = df_copy["Price"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

q5, q95 = y_train.quantile([0.05, 0.95])
y_train = y_train.clip(lower=q5, upper=q95)
#I'm using the 5-95% range for the reason I mentioned in the data exploring findings. I do not want the model to consider outliers, but keep the test set untouched for genuine evaluation. (users might still give bad data, but at least the model will be more tolerant to it and have better performance under those cases)
























num_features = ['Year', 'Mileage', 'Capacity', 'car_age']
cat_features = ['Brand', 'Model', 'Edition', 'Transmission', 'Fuel',
                'Condition', 'Body', 'Location']

cat_features_optional = ['seller_is_business_flag', 'urgent_flag']
num_features_optional = ['car_condition', 'car_condition_capped']














class Clipper(BaseEstimator, TransformerMixin):
    def __init__(self, clip=True, iqr=1.5):
        self.clip = clip
        self.iqr = iqr

    def fit(self, X, y=None):
        X_arr = np.asarray(X, dtype=float)  # works for DataFrame or ndarray
        # ignore NaNs when estimating bounds
        q1 = np.nanpercentile(X_arr, 25, axis=0)
        q3 = np.nanpercentile(X_arr, 75, axis=0)
        iqr = q3 - q1
        self.low_  = q1 - self.iqr * iqr
        self.high_ = q3 + self.iqr * iqr
        return self

    def transform(self, X, y=None):
        X_arr = np.asarray(X, dtype=float)
        if not self.clip:
            return X_arr
        # np.clip broadcasts per-column bounds
        return np.clip(X_arr, self.low_, self.high_)




num_imputer_median = SimpleImputer(strategy='median') #Capacity and Millage are skewed, have out liars, but mean is only good for symmetric data sets, so we use median by default
num_imputer_mean   = SimpleImputer(strategy='mean') 

cat_imputer_mode   = SimpleImputer(strategy='most_frequent') #Fields like Edition, Model, Body can have missing values, but I think it would better if we put in something that exists, instead of inventing one
cat_imputer_const  = SimpleImputer(strategy='constant', fill_value='Unknown')

one_hot_encoder = OneHotEncoder(handle_unknown='ignore')  
ordinal_encoder = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)


cat_core_pipeline = Pipeline(steps=[('imputer', cat_imputer_mode),
                                    ('encoder', one_hot_encoder)])

cat_business_seller_pipeline = Pipeline(steps=[('imputer', cat_imputer_mode),
                                           ('encoder', one_hot_encoder)])

cat_urgent_pipeline = Pipeline(steps=[('imputer', cat_imputer_mode),
                                  ('encoder', one_hot_encoder)])



num_pipeline = Pipeline(steps=[('imputer', num_imputer_median)]) 

num_core_pipeline = Pipeline(steps=[('imputer', num_imputer_median), ('outliers', Clipper())]) #As mentioned earlier, this could go crazy in both ways, so clip.

num_car_condition_capped_pipeline = Pipeline(steps=[('imputer', num_imputer_median)])

num_car_condition_pipeline = Pipeline(steps=[('imputer', num_imputer_median), ('outliers', Clipper())])


preprocessor = ColumnTransformer(transformers= [
    ('num_core', num_core_pipeline, num_features),
    ('cat_core', cat_core_pipeline, cat_features),

    ('num_car_condition_capped', num_car_condition_capped_pipeline, ['car_condition_capped']),
    ('num_car_condition', num_car_condition_pipeline, ['car_condition']),

    ('cat_business_indi', cat_business_seller_pipeline, ['seller_is_business_flag']),
    ('cat_urgent', cat_urgent_pipeline, ['urgent_flag'])
], remainder='drop')

memory = Memory(location="cache_dir", verbose=0)

decision_tree_pipe = Pipeline(
    steps=[('prep', preprocessor), ('model', DecisionTreeRegressor(random_state=42))],
    memory=memory #chatGPT tought me this cache trick that could speed up the grid searching
)



preprocessors = {
    'prep__num_core__imputer': [num_imputer_median, num_imputer_mean],
    'prep__cat_core__imputer': [cat_imputer_mode, cat_imputer_const],
    'prep__cat_core__encoder': [one_hot_encoder, ordinal_encoder],

    'prep__cat_urgent': ['drop', Pipeline([('imputer', cat_imputer_mode), ('encoder', one_hot_encoder)])],
    'prep__cat_business_indi': ['drop', Pipeline([('imputer', cat_imputer_mode), ('encoder', one_hot_encoder)])],

    'prep__num_car_condition' : ['drop', Pipeline([('imputer', num_imputer_median)])],
    'prep__num_car_condition_capped' : ['drop', Pipeline([('imputer', num_imputer_median)])]
}


param_grid = [
    {
        **preprocessors,
        'model': [DecisionTreeRegressor(random_state=42)],
        'model__max_depth': [12, 24, 28], #I started low, but after a few test run, the code seems to like 28. We have a lot of features, so a high depth would make sense
        'model__min_samples_split': [2, 5], 
        'model__min_samples_leaf': [1, 2, 4],
        'model__max_features': ['sqrt', 'log2']}
    ] 

""" {
        **preprocessors,
        'model': [DecisionTreeRegressor(random_state=42)],
        'model__max_depth': [12, 24, 28], #I started low, but after a few test run, grid search seems to like 28. We have a lot of features, so a high depth would make sense
        'model__min_samples_split': [2, 5], 
        'model__min_samples_leaf': [1, 2, 4],
        'model__max_features': ['sqrt', 'log2']},
        #grid search liked all the engineered features except for the business flag
    {
        **preprocessors,
        'model': [RandomForestRegressor(random_state=42, n_jobs=-1)], 
        'model__n_estimators': [200],
        'model__max_depth': [10, 14],
        'model__max_features': [2, 3, 'sqrt'],
        'model__bootstrap': [True]},
        #The random forest is a lot more slower to run compared to the decision tree, also it doesn't work better than the decision tree.
    {
        **preprocessors,
        'model': [BaggingRegressor(estimator=DecisionTreeRegressor(random_state=42),
                                   random_state=42, n_jobs=-1)],
        'model__n_estimators': [100, 300],
        'model__max_samples': [0.5, 1.0],
        'model__max_features': [0.5, 1.0],
        'model__bootstrap': [True],
        'model__bootstrap_features': [False]
    }
    """

cv = ShuffleSplit(n_splits=1, test_size=0.4, random_state=42) #holdout, because the data set is huge

gcv = GridSearchCV(
    estimator= decision_tree_pipe,
    param_grid=param_grid,
    scoring='neg_mean_absolute_error',
    cv=cv,
    n_jobs=1,
    verbose=1,
    refit=True
)

print("training...")
gcv.fit(X_train, y_train)
best_model = gcv.best_estimator_
best_params = gcv.best_params_
best_score = gcv.best_score_

print("Best params:", best_params)
print("Best score:", best_score)


y_predicted = best_model.predict(X_test)
mae = mean_absolute_error(y_test, y_predicted)
rmse = np.sqrt(mean_squared_error(y_test, y_predicted))
r2 = r2_score(y_test, y_predicted)


print(f"Test MAE:  {mae}")
print(f"Test RMSE: {rmse}")
print(f"Test R^2:   {r2}")


#I tried the decision tree first, and it liked all the engineered features except for the business flag, my understanding is that some other fields might already contain similar information that are just better.
#Best score: -928805.8345503095
#Test MAE:  1,798,910
#Test RMSE: 6,532,233


#Best score: -763876.9363414856
#Test MAE:  1,599,685
#Test RMSE: 6,339,038

#Then the random forest doesn't like any of my engineered features, which is fair enough. Because they are "rudimentary" and thus give a lot of noise. Since the random forest regulates on average, it already gets rid of the noise and variance from the core features. It is more accurate, but took a very long time to run, so to be safe, I chose to stick with the decision tree, even if it's 11% less accurate.

#Decision tree based bagging took more than 30 minutes to run on all 8 CPU cores, so I just gave up on it.

dummy_pipe = Pipeline([
    ('prep', preprocessor), 
    ('model', DummyRegressor(strategy='median'))
])

dummy_pipe.fit(X_train, y_train)
y_pred_dummy = dummy_pipe.predict(X_test)
mae = mean_absolute_error(y_test, y_pred_dummy)
rmse = np.sqrt(mean_squared_error(y_test, y_pred_dummy))
r2 = r2_score(y_test, y_pred_dummy)

print(f"Dummy Test MAE:  {mae:,.0f}")
print(f"Dummy Test RMSE: {rmse:,.0f}")
print(f"Dummy Test R^2:   {r2:.3f}")


#The decision tree works the best overall, it's the fastest, and just 11% inaccurate than the random forest. However it is way faster, and considering this is an assignment with a time limit, I wanted to be safe.