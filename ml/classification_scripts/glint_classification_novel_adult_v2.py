'''
KNN Classifier Script

This script was adapted from the decode_images.py script 
from the Kornet project, https://github.com/vayzenb/kornet/blob/master/modelling/decode_images.py

Run from the repository root with:
python ml/classification_scripts/glint_classification_novel_adult_v2.py


The script performs 4-way classification:

1. Loads one extracted training .npy file per novel object.
2. Tests on natural, feature, and shape.
3. Builds a panel containing the test object and three random foils.
4. Shuffles the panel before every trial.
5. Randomly chooses one of the available three training representations.
6. Fits a 1-neighbor standardized KNN classifier.
7. Saves condition-specific and combined CSV results.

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


import pdb
import scipy.stats as stats
from glob import glob as glob


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def parse_args():
    parser = argparse.ArgumentParser(description="Run the novel GLINT classification analysis.")
    parser.add_argument(
        "--features-dir",
        type=Path,
        default=PROJECT_ROOT / "ml" / "extracted_features" / "acts_novel",
        help="Directory containing ConvNeXt/ViT activation folders.",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=PROJECT_ROOT / "results_novel" / "version_2",
        help="Directory in which classification CSVs are saved.",
    )
    parser.add_argument(
        "--classes-file",
        type=Path,
        default=PROJECT_ROOT / "ml" / "classification_scripts" / "glint_classes_novel.csv",
        help="CSV defining the novel object classes.",
    )
    return parser.parse_args()


args = parse_args()


# Define parameters
model_archs = ['convnext', 'vit'] #which architecture to use (e.g., resnet50, convnext, etc.)
print(f"Model architectures: {model_archs}")

conditions = ['natural', 'feature', 'shape'] #which condition to test on (natural, feature, shape)

experiment_version = 'novel' #'novel' or 'familiar' stimuli
print(f"Experiment version: {experiment_version}")

train_n = 1 #how many images to use to train the classifier (1 to mirror human experiment)

n_train_choices = 3 # how many version of training images to sample from(e.g., krar has three versions so we can sample one of those)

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

class_list = pd.read_csv(args.classes_file)


'''
Step 3: Classification (final Version)
Since experiment_version is 'novel', do 4-way classification

'''

print("Starting 4-way classification for novel stimuli")
for model_arch in model_archs:
    print(f"Starting model architecture: {model_arch}", flush=True)

    train_pool = {}
    for label, obj in enumerate(class_list['object']): #loop through each object in the class list and load training activations for that object
        acts = np.load(f'{act_dir}/{model_arch}/{model_arch}_train_{obj}.npy') 
        train_pool[obj] = acts #only take the first train_n activations for training
    
    #Initialize summary dataframe for all conditions for this model
    summary_all_conditions = pd.DataFrame(columns = ['model','classifier','experiment','number_of_train_imgs','condition', 'test_obj',
                                        'obj1', 'obj2', 'obj3', 'obj4', 'filtered_acc', 'pred_label'])
    
    # Loop through conditions
    for condition in conditions:
        summary_condition = pd.DataFrame(columns = ['model','classifier','experiment','number_of_train_imgs','condition', 'test_obj',
                                            'obj1', 'obj2', 'obj3', 'obj4', 'filtered_acc', 'pred_label'])
        experiment = experiment_version
        print(f"Starting condition: {condition}", flush=True)
        y_pred = []
        y_test_cond = []

        # Keep classifier creation only
        if classifier == 'KNN':
            clf = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=1))
        else:
            raise ValueError(f"Unsupported classifier: {classifier}")

        # Loop through each test object
        for test_obj_idx, test_obj in enumerate(class_list['object']):
            print(f"Testing on {test_obj}", flush=True)

            # Load test acts for the specific test object
            test_acts = np.load(f'{act_dir}/{model_arch}/{model_arch}_test_{condition}_{test_obj}.npy')
            
            # Select 4 training objects: test object + 3 random others
            train_objects_base = [test_obj]
            other_objs = [o for o in class_list['object'] if o != test_obj]
            train_objects_base.extend(np.random.choice(other_objs, 3, replace=False).tolist())
            
            # Find correct test label
            correct_label = class_list[class_list['object']==test_obj].index[0]
            
            # Loop through each test image
            for test_img_idx in range(test_acts.shape[0]):
                test_ims = test_acts[test_img_idx, :].reshape(1, -1)

                # Repeat this test image n_repeats times
                for repeat_idx in range(n_repeats):

                    # Shuffle the 4 train objects for THIS trial first (this defines the panel and local label mapping)
                    train_objects = train_objects_base.copy()
                    np.random.shuffle(train_objects)

                    # Sample training activations for the 4 training objects in the PANEL order
                    sampled_train_acts = []
                    sampled_train_labels = []
                    for local_label, obj in enumerate(train_objects):
                        max_idx = min(n_train_choices, train_pool[obj].shape[0])
                        rand_idx = np.random.randint(0, max_idx)
                        sampled_train_acts.append(train_pool[obj][rand_idx, :])
                        sampled_train_labels.append(local_label)

                    sampled_train_acts = np.vstack(sampled_train_acts)
                    sampled_train_labels = np.array(sampled_train_labels)
                    clf.fit(sampled_train_acts, sampled_train_labels)

                    # Predict (local label 0..3 corresponds to train_objects order)
                    prediction_local = clf.predict(test_ims)[0]

                    # Determine correct local label (position of test_obj in the panel)
                    correct_local = train_objects.index(test_obj)

                    score = 1.0 if prediction_local == correct_local else 0.0

                    # Map local prediction to global label for logging and confusion matrix
                    pred_obj_name = train_objects[prediction_local]
                    pred_global_label = class_list[class_list['object'] == pred_obj_name].index[0]

                    y_pred.append(pred_global_label)
                    y_test_cond.append(class_list[class_list['object']==test_obj].index[0])

                    curr_data = pd.Series([
                        model_arch,
                        classifier,
                        experiment,
                        train_n,
                        condition,
                        test_obj,
                        train_objects[0] if len(train_objects) > 0 else None,
                        train_objects[1] if len(train_objects) > 1 else None,
                        train_objects[2] if len(train_objects) > 2 else None,
                        train_objects[3] if len(train_objects) > 3 else None,
                        score,
                        pred_obj_name
                    ], index=summary_condition.columns)
                    summary_condition = pd.concat([summary_condition, curr_data.to_frame().T], ignore_index=True)
        
        # Save results
        summary_condition.to_csv(f'{results_dir}/adult_{model_arch}_{classifier}_{condition}_4way_novel_7-22-26.csv', index=False) # everytime you run it change the date for bookkeeping purposes
        print(f"Results saved! Overall accuracy: {summary_condition['filtered_acc'].mean():.3f}")

        summary_all_conditions = pd.concat([summary_all_conditions, summary_condition], ignore_index=True)

        # Confusion matrix
        cm = confusion_matrix(y_test_cond, y_pred)
        print("Confusion Matrix:")
        print(cm)

    condition_means = summary_all_conditions.groupby('condition')['filtered_acc'].mean()
    print("Accuracy by condition: ")
    print(condition_means)

    summary_all_conditions.to_csv(f'{results_dir}/adult_{model_arch}_{classifier}_all_conditions_4way_novel_7-22-26.csv', index=False)
    print(f"Combined results saved! Overall Model accuracy: {summary_all_conditions['filtered_acc'].mean():.3f}")