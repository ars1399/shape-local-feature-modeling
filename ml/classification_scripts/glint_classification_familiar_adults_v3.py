'''
KNN Classifier Script - Familiar Adult Version

This script was adapted from the decode_images.py script 
from the Kornet project, https://github.com/vayzenb/kornet/blob/master/modelling/decode_images.py

Run from the repository root with:
python ml/classification_scripts/glint_classification_familiar_adults_v3.py
The script will load the extracted activations from the penultimate layer of the model for each of the 18 familiar objects,
and follow these steps:
1. Load the extracted activations for all 18 objects (300 training images per object).

2. Uses 300 training images per object to fit a global StandardScaler and 7-neighbor KNN classifier on the full 18-object training pool.
3. Test on natural, feature, and shape images for each of the 18 objects. 

4. For each test image, it will sample a 9-way panel containing:
    - the test object;
    - two objects from the same animacy category;
    - three objects from each other category.

5. For each test image, it will sample the 9-way panel 100 times, and for each repeat:
    - It will query the global KNN for the nearest neighbors of the test image.
    - It will filter the neighbors to only those whose labels are in the current 9-way panel.
    - It will select the top 7 nearest neighbors from the filtered set.
    - It will perform a majority vote among the selected neighbors to determine the predicted label for the test image.

6. The script will save the results for each condition (natural, feature, shape) in separate CSV files, as well as a combined CSV file containing all conditions. 

'''


import argparse
from pathlib import Path
import pandas as pd
import numpy as np

from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import RidgeClassifierCV, LogisticRegression
from sklearn.neighbors import KNeighborsClassifier, NearestCentroid
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from collections import Counter

import pdb
import scipy.stats as stats
from glob import glob as glob


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def parse_args():
    parser = argparse.ArgumentParser(description="Run the familiar GLINT classification analysis.")
    parser.add_argument(
        "--features-dir",
        type=Path,
        default=PROJECT_ROOT / "ml" / "extracted_features" / "acts_familiar",
        help="Directory containing ConvNeXt/ViT activation folders.",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=PROJECT_ROOT / "results_familiar" / "version_2_results",
        help="Directory in which classification CSVs are saved.",
    )
    parser.add_argument(
        "--classes-file",
        type=Path,
        default=PROJECT_ROOT / "ml" / "classification_scripts" / "glint_classes_familiar.csv",
        help="CSV defining the familiar object classes and categories.",
    )
    return parser.parse_args()


args = parse_args()


def make_clf(classifier_name):
    if classifier_name == 'SVM':
        return make_pipeline(StandardScaler(), SVC(gamma='auto'))
    elif classifier_name == 'Ridge':
        return make_pipeline(StandardScaler(), RidgeClassifierCV())
    elif classifier_name == 'NB':
        return make_pipeline(StandardScaler(), GaussianNB())
    elif classifier_name == 'KNN':
        return make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=7))
    elif classifier_name == 'logistic':
        return make_pipeline(StandardScaler(), LogisticRegression())
    elif classifier_name == 'NC':
        return make_pipeline(StandardScaler(), NearestCentroid())
    raise ValueError(f"Unknown classifier: {classifier_name}")


# Define parameters
model_archs = ['convnext', 'vit'] #which architecture to use (e.g., resnet50, convnext, etc.) 
print(f"Model architectures: {model_archs}")

conditions = ['natural', 'feature', 'shape']

experiment_version = 'familiar' #'novel'
print(f"Experiment version: {experiment_version}")

train_n = 300 #how many images to use to train the classifier
print(f"Number of training images: {train_n}")

classifier = "KNN" #which classifier to use (knn, svm, logreg, etc.)
print(f"Classifier: {classifier}")

n_repeats = 100 #how many times each test image should be repeated
print(f"Number of repeats per test image: {n_repeats}")

act_dir = args.features_dir

results_dir = args.results_dir

results_dir.mkdir(parents=True, exist_ok=True)

'''
Step 2: load object class
'''

#load classes from csv

class_list = pd.read_csv(args.classes_file)

#determine categories (animate, inanimate, etc)
categories = class_list['category'].unique() if experiment_version == 'familiar' else None

'''
Step 3: Classification (final Version)
'''

for model_arch in model_archs:
    print(f"Starting model architecture: {model_arch}", flush=True)
    summary_all_conditions = pd.DataFrame(columns = ['model','classifier','experiment','number_of_train_imgs','condition', 'test_obj', 'test_animacy',
                                        'obj1', 'obj2', 'obj3', 'obj4', 'obj5', 'obj6', 'obj7', 'obj8', 'obj9', 'panel_seed', 'acc', 'pred_label'])
    for condition in conditions:
        # Reset summary_condition for this condition (contains only current condition's results)
        summary_condition = pd.DataFrame(columns = ['model','classifier','experiment','number_of_train_imgs','condition', 'test_obj', 'test_animacy',
                            'obj1', 'obj2', 'obj3', 'obj4', 'obj5', 'obj6', 'obj7', 'obj8', 'obj9', 'panel_seed', 'acc', 'pred_label'])
        
        experiment = experiment_version
        print(f"Starting condition: {condition}", flush=True)
        y_pred = [] # to collect predicted labels for confusion matrix (reset for each condition)
        y_test_cond = [] # to collect true labels for confusion matrix (reset for each condition)
        
        # A. Get unique animacy categories
        animacy_cats = class_list['category'].unique()

        # B(1). Train classifier ONCE on ALL 18 objects using TRAINING features
        print("Loading training data for all 18 objects...", flush=True)
        all_train_acts_list = [] #to collect training activations for all objects (will be stacked into a single array)
        all_train_labels_list = [] #to collect training labels for all objects (will be converted to a single array) 

        for label, obj in enumerate(class_list['object']):
            train_acts_obj = np.load(f'{act_dir}/{model_arch}/{model_arch}_train_{obj}.npy')
            all_train_acts_list.append(train_acts_obj[:train_n, :])
            all_train_labels_list.extend([label] * train_n)

        all_train_acts = np.vstack(all_train_acts_list)
        all_train_labels = np.array(all_train_labels_list)

        print(f"Training data shape: {all_train_acts.shape}.")
        print("")
        print("Training data shape is the dimensions of the arrary (# of training images, # of features per sample)")

        print("Loaded full 18-object training pool.", flush=True)

        # Fit a global scaler and KNN on the full 18-object pool (humans trained on all experience)
        scaler = StandardScaler().fit(all_train_acts)
        all_train_acts_scaled = scaler.transform(all_train_acts)

        # global K for KNN decisions 
        global_k = 7
        global_knn = KNeighborsClassifier(n_neighbors=global_k)
        global_knn.fit(all_train_acts_scaled, all_train_labels)

        # convenience values
        n_total_train = all_train_acts.shape[0]


        # Step 1: Loop through each test object
        for test_obj_idx, test_obj in enumerate(class_list['object']):
            print(f"Testing on {test_obj}", flush=True)

            # Load test acts for the specific test object (Test folder) 
            test_acts = np.load(f'{act_dir}/{model_arch}/{model_arch}_test_{condition}_{test_obj}.npy')
            
            # Get the animacy category of the test object
            test_animacy = class_list[class_list['object']==test_obj]['category'].values[0]
            
            # Select 9 training objects: test image (test_obj) + 2 others from same category + 3 from each other category
            train_objects_base = [test_obj]  # Start with the test object
            
            #Need to ensure that there are 3 animate natural, 3 inanimate natural, and 3 inanimate artificial in the training set
            for animacy in animacy_cats:

                # Get all objects in this animacy category
                objs_in_category = class_list[class_list['category'] == animacy]['object'].values
                
                # Same category as test object - add 2 others (excluding test_obj)
                if animacy == test_animacy:
                    other_objs = [o for o in objs_in_category if o != test_obj] # exclude the test object itself
                    train_objects_base.extend(other_objs[:2]) # add the first 2 other objects from the same category
                else:
                    # Different category - add 3 objects
                    train_objects_base.extend(objs_in_category[:3])
            
            # Find correct test label - the index in the 18-class system
            correct_label = class_list[class_list['object']==test_obj].index[0]

            # Build the 9-way candidate label set for this test object.
            test_obj_labels = [class_list[class_list['object']==obj].index[0] for obj in train_objects_base]

            # Restrict training data to the 9 candidates and fit a panel-specific classifier.
            candidate_mask = np.isin(all_train_labels, test_obj_labels)
            candidate_train_acts = all_train_acts[candidate_mask]
            candidate_train_labels = all_train_labels[candidate_mask]

            # Fit the classifier on the candidate training data
            clf_9way = make_clf(classifier)
            clf_9way.fit(candidate_train_acts, candidate_train_labels)
            
            # Loop through each test image in test_acts
            for test_img_idx in range(test_acts.shape[0]):
                test_ims = test_acts[test_img_idx, :].reshape(1, -1)

                # repeat this test image n_repeats times (with per-repeat foil resampling)
                for _ in range(n_repeats):

                    # draw a reproducible panel seed for this repeat and use it for sampling
                    panel_seed = np.random.randint(0, 2**31 - 1)
                    rng = np.random.RandomState(panel_seed)

                    # Sample foils per repeat while preserving 1 (target) + 2 same-cat + 3 + 3 structure
                    objs_same_cat = class_list[class_list['category'] == test_animacy]['object'].values.tolist()
                    same_choices = list(rng.choice([o for o in objs_same_cat if o != test_obj], size=2, replace=False))

                    # Sample 3 objects from each of the other animacy categories
                    other_choices = []

                    # Loop through each animacy category and sample 3 objects from it, excluding the test object's category
                    for animacy in animacy_cats:

                        # if the animacy category is the same as the test object's category, skip it
                        if animacy == test_animacy:
                            continue

                        # Get all objects in this animacy category
                        objs_in_cat = class_list[class_list['category'] == animacy]['object'].values.tolist() # get all objects in this category
                        other_choices.extend(list(rng.choice(objs_in_cat, size=3, replace=False))) # sample 3 objects from this category and add them to the other_choices list

                    # Combine the test object, same-category choices, and other-category choices into a single list of training objects and shuffle them
                    train_objects = [test_obj] + same_choices + other_choices
                    rng.shuffle(train_objects) # shuffle the order of the training objects

                    # Map the 9 object names to their indices in the full 18-object classifier
                    test_obj_labels = [class_list[class_list['object'] == obj].index[0] for obj in train_objects]

                    # Neighbor-masking: query global KNN for all training neighbors (ordered)
                    test_scaled = scaler.transform(test_ims)
                    dists, idxs = global_knn.kneighbors(test_scaled, n_neighbors=n_total_train) # get distances and indices of all training samples
                    neighbor_labels = all_train_labels[idxs[0]] # get the labels of the neighbors (ordered by distance)
                    neighbor_dists = dists[0] # get the distances of the neighbors (ordered by distance)

                    # Keep only neighbors whose label is in the current panel
                    panel_mask = np.isin(neighbor_labels, test_obj_labels)
                    cand_labels_ordered = neighbor_labels[panel_mask]
                    cand_dists_ordered = neighbor_dists[panel_mask]

                    # Select top global_k nearest candidate neighbors (equivalent to k-NN on subset)
                    k_sel = min(global_k, cand_labels_ordered.shape[0])
                    sel_labels = cand_labels_ordered[:k_sel]
                    sel_dists = cand_dists_ordered[:k_sel]
                    

                    # Majority vote among the selected neighbors
                    if len(sel_labels) == 0:
                        prediction = test_obj_labels[0]  # fallback - choose the first panel label (deterministic by seed) essentially a random guess among the 9 candidates
                    else:
                    # majority vote
                        prediction = Counter(sel_labels).most_common(1)[0][0]

                    # Score: 1 if correct, 0 otherwise
                    if prediction == correct_label:
                        score = 1.0
                    else:
                        score = 0.0
                    
                    # Collect predictions and true labels for confusion matrix
                    y_pred.append(prediction)
                    y_test_cond.append(correct_label)
                    
                    # Get the predicted label name
                    pred_label_name = class_list.iloc[prediction]['object'] # new column with the model's chosen object label

                    # Record the results for this test image and repeat
                    curr_data = pd.Series([
                        model_arch,
                        classifier,
                        experiment,
                        train_n,
                        condition,
                        test_obj,
                        test_animacy,
                        train_objects[0] if len(train_objects) > 0 else None,
                        train_objects[1] if len(train_objects) > 1 else None,
                        train_objects[2] if len(train_objects) > 2 else None,
                        train_objects[3] if len(train_objects) > 3 else None,
                        train_objects[4] if len(train_objects) > 4 else None,
                        train_objects[5] if len(train_objects) > 5 else None,
                        train_objects[6] if len(train_objects) > 6 else None,
                        train_objects[7] if len(train_objects) > 7 else None,
                        train_objects[8] if len(train_objects) > 8 else None,
                        panel_seed,
                        score,
                        pred_label_name      # new column with the model's chosen object label
                    ], index=summary_condition.columns)

                    # Append the current data to the summary_condition DataFrame
                    summary_condition = pd.concat([summary_condition, curr_data.to_frame().T], ignore_index=True)
        
        # Save condition-specific results
        summary_condition.to_csv(f'{results_dir}/{model_arch}_{classifier}_{condition}_9way.csv', index=False)
        print(f"Results saved! Overall accuracy: {summary_condition['acc'].mean():.3f}")

        # Append this condition's results to the all-conditions dataframe
        summary_all_conditions = pd.concat([summary_all_conditions, summary_condition], ignore_index=True)

        # Display confusion matrix
        from sklearn.metrics import confusion_matrix
        cm = confusion_matrix(y_test_cond, y_pred)
        print("Confusion Matrix:")
        print(cm)

    # Print a diagnostic summary of accuracy by condition
    condition_means = summary_all_conditions.groupby('condition')['acc'].mean()
    print("Accuracy by condition: ")
    print(condition_means)

    # Save combined results for all conditions
    summary_all_conditions.to_csv(f'{results_dir}/{model_arch}_{classifier}_all_conditions_9way_6-30-26.csv', index=False)
    print(f"Combined results saved! Overall Model accuracy: {summary_all_conditions['acc'].mean():.3f}")
