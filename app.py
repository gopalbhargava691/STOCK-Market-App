import streamlit as st
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

st.title('Indian Stock Up/Down Predictor (CSV Upload)')

st.write('Upload a CSV file with columns: Date, Open, High, Low, Close, Volume (NSE CSV supported)')

uploaded_file = st.file_uploader('Choose a CSV file', type='csv')

if uploaded_file is not None:
    try:
        df = pd.read_csv(uploaded_file)
        # Auto-rename common NSE column names
        rename_map = {
            'OPEN': 'Open', 'HIGH': 'High', 'LOW': 'Low', 'CLOSE': 'Close',
            'TOTTRDQTY': 'Volume', 'VOLUME': 'Volume',
            'Open Price': 'Open', 'High Price': 'High', 'Low Price': 'Low', 'Close Price': 'Close',
            'Total Traded Quantity': 'Volume', 'CH_OPENING_PRICE': 'Open', 'CH_TRADE_HIGH_PRICE': 'High',
            'CH_TRADE_LOW_PRICE': 'Low', 'CH_CLOSING_PRICE': 'Close', 'CH_TOT_TRADED_QTY': 'Volume'
        }
        df.rename(columns=rename_map, inplace=True)
        # Remove commas and convert to float
        for col in ['Open', 'High', 'Low', 'Close', 'Volume']:
            if col in df.columns:
                df[col] = df[col].astype(str).str.replace(',', '').astype(float)
        st.write('Recent Data:', df.tail())
        required_cols = {'Open', 'High', 'Low', 'Close', 'Volume'}
        if not required_cols.issubset(df.columns):
            st.error(f'CSV must contain columns: {required_cols}')
        else:
            df['Target'] = (df['Close'].shift(-1) > df['Close']).astype(int)
            df = df.dropna()
            features = df[['Open', 'High', 'Low', 'Close', 'Volume']]
            target = df['Target']
            X_train, X_test, y_train, y_test = train_test_split(features, target, test_size=0.2, random_state=42)
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)
            model = LogisticRegression()
            model.fit(X_train_scaled, y_train)
            accuracy = model.score(X_test_scaled, y_test)
            st.write(f'Model accuracy: {accuracy:.2f}')
            latest_features = scaler.transform([features.iloc[-1]])
            prediction = model.predict(latest_features)[0]
            st.write(f'Prediction for next day: {"Up" if prediction == 1 else "Down"}')
    except Exception as e:
        st.error(f'Error processing file: {e}')
else:
    st.info('Please upload a CSV file to get a prediction.')
