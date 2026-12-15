from flask import Flask, render_template, request
import pickle as pkl

with open('iris.pkl','rb') as f:
    model=pkl.load(f)
    
app=Flask(__name__)


@app.route('/',methods=['GET','POST'])
def iris():
    if request.method=='POST':
        a=float(request.form['a'])
        b=float(request.form['b'])
        c=float(request.form['c'])
        d=float(request.form['d'])
        prediction=model.predict([[a,b,c,d]])
        return render_template('index.html',result=str(prediction)[2:-2])
    
    else:
        return render_template('index.html')
    
    
app.run(debug=True)