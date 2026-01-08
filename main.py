import yfinance as yf
import numpy as np
from sklearn.svm import SVR
import matplotlib.pyplot as plt

dates = []
prices = []

def get_data(ticker, start_date, end_date):
    data = yf.download(ticker, start=start_date, end=end_date, progress=False)
    
    for index, row in data.iterrows():
        dates.append(int(index.day))  
        prices.append(float(row['Close']))
    
    return

def predict_price(dates, prices, x):
	dates = np.reshape(dates,(len(dates), 1))

	svr_lin = SVR(kernel= 'linear', C= 1e3)
	svr_poly = SVR(kernel= 'poly', C= 1e3, degree= 2)
	svr_rbf = SVR(kernel= 'rbf', C= 1e3, gamma= 0.1) 
	svr_rbf.fit(dates, prices) 
	svr_lin.fit(dates, prices)
	svr_poly.fit(dates, prices)

	plt.scatter(dates, prices, color= 'black', label= 'Data')
	plt.plot(dates, svr_rbf.predict(dates), color= 'red', label= 'RBF model') 
	plt.plot(dates,svr_lin.predict(dates), color= 'green', label= 'Linear model') 
	plt.plot(dates,svr_poly.predict(dates), color= 'blue', label= 'Polynomial model') 
	plt.xlabel('Date')
	plt.ylabel('Price')
	plt.title('Support Vector Regression')
	plt.legend()
	plt.show()

	return svr_rbf.predict(x)[0], svr_lin.predict(x)[0], svr_poly.predict(x)[0]

get_data("VOO", "2022-01-01", "2022-01-30")

predicted_price = predict_price(dates, prices, 19)  