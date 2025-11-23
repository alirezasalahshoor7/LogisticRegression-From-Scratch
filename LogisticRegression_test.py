from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from LogisticRegression import LogisticRegression

cancer_dataset=load_breast_cancer()
features,labels=cancer_dataset.data,cancer_dataset.target

train_features,test_features,train_labels,test_labels=train_test_split(features,labels,test_size=0.2,random_state=1)

model=LogisticRegression()
model.fit(train_features,train_labels)

# you may scale the data using standard scaler to prevent overflow

print("Model's accuracy : ",model.score(test_features,test_labels)*100)
