from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
import matplotlib.pyplot as plt

digits=load_digits()

x=digits.data
y=digits.target

x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.2,random_state=42)

model = MLPClassifier(hidden_layer_sizes=(64,64),max_iter=1000,random_state=42)
model.fit(x_train,y_train)

accuracy = model.score(x_test,y_test)
print("accuracy: " + str(100*accuracy))
predictions = model.predict(x_test)



for i in range(len(predictions)):
    if predictions[i] != y_test[i]:
        image=x_test[i].reshape(8,8)
        print((model.predict_proba(x_test[i].reshape(1,64))).round(4))
        plt.imshow(image, cmap="gray")
        plt.title("Prediction: " + str(predictions[i]) + "Actual: " + str(y_test[i]))
        plt.show()
        
