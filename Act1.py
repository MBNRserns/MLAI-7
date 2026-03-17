#SVM - Support Vectar Machine
import pandas as pd
import matplotlib.pyplot as plt
from sklearn import datasets
import seaborn as sns

cancer_dict = datasets.load_breast_cancer()
data = pd.DataFrame(cancer_dict.data)
data.columns=cancer_dict.feature_names
data['isCancer']=cancer_dict.target

print(data.head())
print(data.info())

y = data['isCancer']
data.drop("isCancer",axis=1)
x=data

from sklearn.model_selection import train_test_split
xtrain,xtest,ytrain,ytest=train_test_split(x,y,test_size=0.2,random_state=50)

from sklearn import svm
classifier = svm.SVC(kernel = 'linear')
classifier.fit(xtrain,ytrain)
ypredict=classifier.predict(xtest)

from sklearn.metrics import confusion_matrix,accuracy_score

acc=accuracy_score(ytest,ypredict)
print(acc*100)
matrix=confusion_matrix(ytest,ypredict)
sns.heatmap(matrix,annot=True,fmt='d')
plt.title('SVM')
plt.xlabel('actual')
plt.ylabel('predicted')
plt.show()