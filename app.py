import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

from src.explain import explain
from src.preprocessing import engineer_features

# Ames, Iowa sales recorded 2006-2010; outside this range the model extrapolates.
DATA_YEARS = (2006, 2010)
TOP_FEATURES = 10
# Ames MSSubClass codes for the house styles offered below
MS_SUBCLASS_BY_STYLE = {'1Story': 20, '2Story': 60, '1.5Fin': 50, 'SLvl': 80, 'SFoyer': 85}
BASEMENT_CATEGORICALS = ['BsmtQual', 'BsmtCond', 'BsmtExposure', 'BsmtFinType1', 'BsmtFinType2']
GARAGE_CATEGORICALS = ['GarageType', 'GarageFinish', 'GarageQual', 'GarageCond']

@st.cache_resource
def load_model():
    try:
        return joblib.load('models/model.joblib')
    except FileNotFoundError:
        st.error("⚠️ Error: Model file not found.")
        st.stop()

model = load_model()

# 2. STREAMLIT APP SETUP
st.set_page_config(page_title="Dream House Predictor", page_icon="🏡", layout="centered")

st.markdown("<h1 style='text-align: center; color: #2E86C1;'>🏡 Dream House Price Prediction</h1>", unsafe_allow_html=True)
# st.markdown("<p style='text-align: center;'>Fill in the <b>Required Fields (*)</b> to get an instant valuation.</p>", unsafe_allow_html=True)
st.caption(f"Trained on house sales in Ames, Iowa ({DATA_YEARS[0]}–{DATA_YEARS[1]}). "
           "Prices are in those years' US dollars.")
st.markdown("---")

with st.form("prediction_form"):
    
    st.subheader("🌟 Essential Information (Required)")
    
    col1, col2 = st.columns(2)
    
    with col1:
        neighborhood = st.selectbox("Neighborhood *", 
            ['NAmes', 'CollgCr', 'OldTown', 'Edwards', 'Somerst', 
             'NridgHt', 'Gilbert', 'Sawyer', 'NWAmes', 'SawyerW', 
             'Mitchel', 'BrkSide', 'Crawfor', 'IDOTRR', 'NoRidge', 
             'Timber', 'StoneBr', 'SWISU', 'ClearCr', 'MeadowV', 
             'BrDale', 'Blmngtn', 'Veenker', 'NPkVill', 'Blueste'])
        
        first_flr_sf = st.number_input("1st Floor Area (sq ft) *", 300, 5000, 1100)
        second_flr_sf = st.number_input("2nd Floor Area (sq ft)", 0, 2500, 0,
                                        help="0 for single-storey houses")
        
        overall_qual = st.slider("Overall Quality (1-10) *", 1, 10, 5, help="5 is Average, 10 is Luxury")

    with col2:
        year_built = st.number_input("Year Built *", 1870, 2025, 2000)
        
        tot_rms_abv_grd = st.number_input("Total Rooms *", 2, 14, 6)
        garage_cars = st.selectbox("Garage Capacity (Cars) *", [0, 1, 2, 3, 4], index=2)

    st.markdown("---")

    with st.expander("🛠️ Advanced Options (Click to Expand)"):
        st.info("You can leave these as default, or change them for better accuracy.")
        
        adv_col1, adv_col2 = st.columns(2)
        
        with adv_col1:
            lot_area = st.number_input("Lot Area (sq ft)", 1000, 100000, 10000)
            total_bsmt_sf = st.number_input("Basement Area (sq ft)", 0, 3000, 1000)
            bedroom_abv_gr = st.number_input("Bedrooms", 0, 8, 3)
            full_bath = st.number_input("Full Bathrooms", 0, 4, 2)
            half_bath = st.number_input("Half Bathrooms", 0, 2, 1)
            
        with adv_col2:
            ms_zoning = st.selectbox("Zoning", ['RL', 'RM', 'C (all)', 'FV', 'RH'])
            house_style = st.selectbox("House Style", ['1Story', '2Story', '1.5Fin', 'SLvl', 'SFoyer'])
            overall_cond = st.slider("Condition (1-10)", 1, 10, 5)
            year_remod = st.number_input("Year Remodeled", 1950, 2025, 2000)
            garage_area = st.number_input("Garage Area (sq ft)", 0, 1500, 500)

        st.markdown("Price Factors")
        ext_col1, ext_col2 = st.columns(2)
        with ext_col1:
            yr_sold = st.number_input("Year Sold", DATA_YEARS[0], DATA_YEARS[1], DATA_YEARS[1])
        with ext_col2:
            mo_sold = st.selectbox("Month Sold", list(range(1, 13)))
            
        bldg_type = '1Fam' 
        lot_config = 'Inside'

    default_values = {
        'MSSubClass': 20, 'LotFrontage': 69.0, 'Street': 'Pave', 'Alley': 'None', 
        'LotShape': 'Reg', 'LandContour': 'Lvl', 'Utilities': 'AllPub', 'LandSlope': 'Gtl', 
        'Condition1': 'Norm', 'Condition2': 'Norm', 'RoofStyle': 'Gable', 
        'RoofMatl': 'CompShg', 'Exterior1st': 'VinylSd', 'Exterior2nd': 'VinylSd', 
        'MasVnrType': 'None', 'MasVnrArea': 0, 'ExterQual': 'TA', 'ExterCond': 'TA', 
        'Foundation': 'PConc', 'BsmtQual': 'TA', 'BsmtCond': 'TA', 'BsmtExposure': 'No', 
        'BsmtFinType1': 'Unf', 'BsmtFinSF1': 0, 'BsmtFinType2': 'Unf', 'BsmtFinSF2': 0, 
        'BsmtUnfSF': 0, 'Heating': 'GasA', 'HeatingQC': 'Ex', 'CentralAir': 'Y', 
        'Electrical': 'SBrkr', 'LowQualFinSF': 0, 
        'BsmtFullBath': 0, 'BsmtHalfBath': 0, 'KitchenAbvGr': 1, 'KitchenQual': 'TA', 
        'Functional': 'Typ', 'Fireplaces': 1, 'FireplaceQu': 'Gd', 'GarageType': 'Attchd', 
        'GarageFinish': 'RFn', 'GarageQual': 'TA', 'GarageCond': 'TA', 
        'PavedDrive': 'Y', 'WoodDeckSF': 0, 'OpenPorchSF': 0, 'EnclosedPorch': 0, 
        '3SsnPorch': 0, 'ScreenPorch': 0, 'PoolArea': 0, 'PoolQC': 'None', 'Fence': 'None', 
        'MiscFeature': 'None', 'MiscVal': 0, 'SaleType': 'WD', 'SaleCondition': 'Normal',
        'BldgType': bldg_type, 'LotConfig': lot_config
    }

    submitted = st.form_submit_button("💰 Predict Value", type="primary")

if submitted:
    errors = []
    if year_remod < year_built:
        errors.append("Year Remodeled cannot be before Year Built.")
    if yr_sold < year_built:
        errors.append("Year Sold cannot be before Year Built.")
    gr_liv_area = first_flr_sf + second_flr_sf  # Ames: GrLivArea = 1st + 2nd + low-quality finished
    if house_style == '1Story' and second_flr_sf > 0:
        errors.append("A 1-storey house can't have a 2nd floor area — set it to 0 or change House Style.")
    if house_style == '2Story' and second_flr_sf == 0:
        errors.append("A 2-storey house needs a 2nd floor area.")
    if garage_cars == 0 and garage_area > 0:
        errors.append("Garage area must be 0 when garage capacity is 0.")
    if total_bsmt_sf > gr_liv_area * 2:
        errors.append("Basement area seems unusually large compared to living area — please double-check.")

    if errors:
        for e in errors:
            st.warning(f"⚠️ {e}")
        st.stop()
    user_input = {
        'Neighborhood': neighborhood, 'LotArea': lot_area, 'MSZoning': ms_zoning,
        'HouseStyle': house_style, 'OverallQual': overall_qual, 'OverallCond': overall_cond, 
        'YearBuilt': year_built, 'YearRemodAdd': year_remod, 'GrLivArea': gr_liv_area, 
        'TotalBsmtSF': total_bsmt_sf, 'BedroomAbvGr': bedroom_abv_gr, 'FullBath': full_bath, 
        'HalfBath': half_bath, 'TotRmsAbvGrd': tot_rms_abv_grd, 'GarageCars': garage_cars, 
        'GarageArea': garage_area, 'YrSold': yr_sold, 'MoSold': mo_sold,
        '1stFlrSF': first_flr_sf, '2ndFlrSF': second_flr_sf,
        'MSSubClass': MS_SUBCLASS_BY_STYLE[house_style],
        # Basement treated as unfinished so TotalBsmtSF = BsmtFinSF1 + BsmtFinSF2 + BsmtUnfSF, as in the data
        'BsmtUnfSF': total_bsmt_sf,
        'GarageYrBlt': year_built if garage_cars > 0 else 0,
    }
    # Missing basement/garage is NaN in the training data (imputed as 'None' by the pipeline)
    if total_bsmt_sf == 0:
        user_input.update({c: np.nan for c in BASEMENT_CATEGORICALS})
    if garage_cars == 0:
        user_input.update({c: np.nan for c in GARAGE_CATEGORICALS})

    full_data_dict = {**default_values, **user_input}
    df_input = pd.DataFrame([full_data_dict])

    try:
        df_processed = engineer_features(df_input)
        log_prediction = model.predict(df_processed)[0]
        price = np.expm1(log_prediction)

        st.success(f"🏡 Estimated Value: **${price:,.2f}**")
        if price > 200000:
            st.balloons()

        # Per-prediction explanation (XGBoost's built-in TreeSHAP contributions)
        with st.expander("🔍 Why this price?"):
            explanation = explain(model, df_processed)
            top = explanation.contributions.head(TOP_FEATURES)
            effect_pct = (np.exp(top) - 1) * 100  # contributions are additive in log-price
            st.caption(
                f"Starting from the model's baseline of ${np.expm1(explanation.base_log_price):,.0f}, "
                "each bar shows how much a feature moved this estimate up or down."
            )
            fig, ax = plt.subplots(figsize=(8, 5))
            ax.barh(effect_pct.index[::-1], effect_pct.values[::-1],
                    color=['#2E86C1' if v >= 0 else '#C0392B' for v in effect_pct.values[::-1]])
            ax.axvline(0, color='grey', linewidth=0.8)
            ax.set_xlabel("Effect on estimated price (%)")
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

    except (ValueError, KeyError) as e:
        st.error(f"Could not make a prediction from these inputs: {e}")