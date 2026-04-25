import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import geopandas as gpd
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (classification_report, confusion_matrix,
                             ConfusionMatrixDisplay, roc_curve, roc_auc_score)
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import silhouette_score
import statsmodels.api as sm
import warnings
import requests, os

warnings.filterwarnings('ignore')

st.set_page_config(page_title="Zara - Analiza Activitatii", layout="wide")
st.title("Analiza activitatii Zara (Inditex) si posibilitatile de extindere")
st.caption("Sursa date: Kaggle — ZARA Sales DS")

@st.cache_data
def load_data():
    df = pd.read_csv('zara_sales.csv', sep=';')
    df.columns = [c.strip() for c in df.columns]
    df['price'] = pd.to_numeric(df['price'], errors='coerce')
    df['Sales Volume'] = pd.to_numeric(df['Sales Volume'], errors='coerce')
    return df

df = load_data()

page = st.sidebar.radio("", [
    "Streamlit",
    "Valori Lipsa & Extreme",
    "Codificare si scalare",
    "Statistici si Grupari",
    "GeoPandas",
    "Clusterizare ",
    "Regresie Logistica",
    "Regresie Multipla"
])



if page == "Streamlit":
    st.header("Afisare si reprezentari grafice")

    col1, col2, col3 = st.columns(3)
    col1.metric("Total produse", f"{len(df):,}")
    col2.metric("Pret mediu (USD)", f"${df['price'].mean():.2f}")
    col3.metric("Categorii", df['terms'].nunique())

    st.subheader("Primele 10 inregistrari")
    st.dataframe(df[['name', 'terms', 'section', 'price', 'Sales Volume',
                      'Product Position', 'Promotion', 'Seasonal']].head(10))

    st.subheader("Statistici descriptive")
    st.dataframe(df[['price', 'Sales Volume']].describe().round(2))

    st.subheader("Distributie categorii produse")
    fig, ax = plt.subplots()
    df['terms'].value_counts().plot(kind='bar', ax=ax,
                                    color='steelblue', edgecolor='black')
    ax.set_title('Numar produse pe categorie')
    ax.set_ylabel('Numar')
    ax.set_xlabel('Categorie')
    ax.tick_params(axis='x', rotation=45)
    plt.tight_layout()
    st.pyplot(fig)

    st.subheader("Distributie pe sectiune (MAN / WOMAN)")
    fig2, ax2 = plt.subplots()
    df['section'].value_counts().plot(kind='pie', ax=ax2,
                                      autopct='%1.1f%%', startangle=90)
    ax2.set_title('MAN vs WOMAN')
    ax2.set_ylabel('')
    st.pyplot(fig2)


elif page == "Valori Lipsa & Extreme":
    st.header("2. Tratarea valorilor lipsa si a valorilor extreme")

    st.subheader("2.1 Valori lipsa")
    missing = df.isnull().sum()
    missing_df = pd.DataFrame({
        'Coloana': missing.index,
        'Valori lipsa': missing.values,
        'Procent (%)': (missing.values / len(df) * 100).round(2)
    })
    missing_df = missing_df[missing_df['Valori lipsa'] > 0]

    if missing_df.empty:
        st.info("Nu exista valori lipsa in dataset.")
    else:
        st.dataframe(missing_df.reset_index(drop=True))

    df_clean = df.copy()
    df_clean['description'].fillna('Fara descriere', inplace=True)
    df_clean['Sales Volume'].fillna(df_clean['Sales Volume'].median(), inplace=True)
    st.success(f"Valori lipsa tratate. Total ramas: {df_clean.isnull().sum().sum()}")

    

    st.subheader("2.2 Valori extreme — metoda IQR aplicata pe coloana price")

    col1, col2 = st.columns(2)
    with col1:
        fig1, ax1 = plt.subplots()
        ax1.boxplot(df_clean['price'].dropna())
        ax1.set_title('Inainte de tratare')
        ax1.set_ylabel('Pret (USD)')
        st.pyplot(fig1)

    Q1 = df_clean['price'].quantile(0.25)
    Q3 = df_clean['price'].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    df_clean = df_clean[
        (df_clean['price'] >= lower) & (df_clean['price'] <= upper)
    ]

    with col2:
        fig2, ax2 = plt.subplots()
        ax2.boxplot(df_clean['price'])
        ax2.set_title('Dupa tratare')
        ax2.set_ylabel('Pret (USD)')
        st.pyplot(fig2)

    st.info(f"Interval acceptat: ${lower:.2f} — ${upper:.2f} "
            f"| Produse ramase: {len(df_clean):,}")



elif page == "Codificare si scalare":
    st.header("3. Metode de codificare si metode de scalare")

    df_c = df.copy()
    Q1, Q3 = df_c['price'].quantile(0.25), df_c['price'].quantile(0.75)
    IQR = Q3 - Q1
    df_c = df_c[
        (df_c['price'] >= Q1 - 1.5*IQR) & (df_c['price'] <= Q3 + 1.5*IQR)
    ].dropna(subset=['price', 'Sales Volume'])

    st.subheader("3.1 Codificarea variabilelor categorice (Label Encoding)")
    st.write("Variabilele categorice sunt transformate in valori numerice.")

    le = LabelEncoder()
    for col in ['Promotion', 'Seasonal', 'Product Position', 'section']:
        df_c[col + '_enc'] = le.fit_transform(df_c[col].astype(str))

    col1, col2 = st.columns(2)
    with col1:
        st.write("**Promotion:**")
        le_p = LabelEncoder()
        le_p.fit(df_c['Promotion'].astype(str))
        st.dataframe(pd.DataFrame({
            'Valoare originala': le_p.classes_,
            'Cod': le_p.transform(le_p.classes_)
        }))

        st.write("**Seasonal:**")
        le_s = LabelEncoder()
        le_s.fit(df_c['Seasonal'].astype(str))
        st.dataframe(pd.DataFrame({
            'Valoare originala': le_s.classes_,
            'Cod': le_s.transform(le_s.classes_)
        }))

    with col2:
        st.write("**Product Position:**")
        le_pos = LabelEncoder()
        le_pos.fit(df_c['Product Position'].astype(str))
        st.dataframe(pd.DataFrame({
            'Valoare originala': le_pos.classes_,
            'Cod': le_pos.transform(le_pos.classes_)
        }))

        st.write("**Section (MAN/WOMAN):**")
        le_g = LabelEncoder()
        le_g.fit(df_c['section'].astype(str))
        st.dataframe(pd.DataFrame({
            'Valoare originala': le_g.classes_,
            'Cod': le_g.transform(le_g.classes_)
        }))

    

    st.subheader("3.2 Scalarea variabilelor numerice (StandardScaler)")
    st.write("Formula: z = (x − μ) / σ  →  medie = 0, deviatie standard = 1")

    scaler = StandardScaler()
    scaled = pd.DataFrame(
        scaler.fit_transform(df_c[['price', 'Sales Volume']]),
        columns=['price', 'Sales Volume']
    )
    st.write("Primele 5 randuri dupa scalare:")
    st.dataframe(scaled.head().round(4))

    fig, ax = plt.subplots()
    scaled.boxplot(ax=ax)
    ax.axhline(0, color='red', linestyle='--', linewidth=1)
    ax.set_title('Distributie dupa StandardScaler')
    st.pyplot(fig)



elif page == "Statistici si Grupari":
    st.header("4. Prelucrari statistice, gruparea si agregarea datelor, functii de grup")

    df_c = df.copy()
    Q1, Q3 = df_c['price'].quantile(0.25), df_c['price'].quantile(0.75)
    IQR = Q3 - Q1
    df_c = df_c[
        (df_c['price'] >= Q1 - 1.5*IQR) & (df_c['price'] <= Q3 + 1.5*IQR)
    ]

    st.subheader("4.1 Grupare si agregare dupa categorie")
    by_terms = df_c.groupby('terms').agg(
        Nr_Produse=('Product ID', 'count'),
        Pret_Mediu=('price', 'mean'),
        Pret_Max=('price', 'max'),
        Volum_Mediu=('Sales Volume', 'mean')
    ).round(2).sort_values('Volum_Mediu', ascending=False)
    st.dataframe(by_terms)

    fig, ax = plt.subplots()
    by_terms['Pret_Mediu'].sort_values().plot(
        kind='barh', ax=ax, color='steelblue', edgecolor='black'
    )
    ax.set_title('Pret mediu pe categorie')
    ax.set_xlabel('Pret mediu (USD)')
    plt.tight_layout()
    st.pyplot(fig)

    st.subheader("4.2 Grupare multipla: Promotie x Sezonier")
    combined = df_c.groupby(['Promotion', 'Seasonal']).agg(
        Nr_Produse=('Product ID', 'count'),
        Pret_Mediu=('price', 'mean'),
        Volum_Mediu=('Sales Volume', 'mean')
    ).round(2)
    st.dataframe(combined)

    st.subheader("4.3 Functii de grup — Top 10 produse dupa volum vanzari")
    top10 = df_c.nlargest(10, 'Sales Volume')[
        ['name', 'terms', 'price', 'Sales Volume', 'Promotion']
    ].reset_index(drop=True)
    st.dataframe(top10)

    st.subheader("4.4 Volum mediu vanzari dupa pozitie in magazin")
    by_pos = df_c.groupby('Product Position')['Sales Volume'].mean().round(2)
    fig2, ax2 = plt.subplots()
    by_pos.plot(kind='bar', ax=ax2, color='coral', edgecolor='black')
    ax2.set_title('Volum mediu vanzari pe pozitie in magazin')
    ax2.set_ylabel('Volum mediu')
    ax2.tick_params(axis='x', rotation=0)
    st.pyplot(fig2)


elif page == "GeoPandas":
    st.header("5. Utilizare GeoPandas")
    st.caption("Date reale: Inditex Annual Report 2023 — numar magazine pe tara in Europa")

    inditex_europe = {
        'Spain': 1761, 'Portugal': 391, 'France': 311, 'Italy': 297,
        'Germany': 156, 'Netherlands': 80, 'Belgium': 63, 'Switzerland': 52,
        'Poland': 220, 'Romania': 84, 'Czech Rep.': 60, 'Greece': 110,
        'Turkey': 534, 'Sweden': 60, 'Norway': 36, 'Denmark': 35,
        'Finland': 30, 'Austria': 55, 'Hungary': 50, 'Bulgaria': 35
    }
    inditex_df = pd.DataFrame(
        list(inditex_europe.items()), columns=['Country', 'Nr_Magazine']
    )

    shp_path = 'ne_110m_admin_0_countries.shp'
    if not os.path.exists(shp_path):
        url = "https://naturalearth.s3.amazonaws.com/110m_cultural/ne_110m_admin_0_countries.zip"
        r = requests.get(url)
        with open('ne.zip', 'wb') as f:
            f.write(r.content)
        import zipfile
        with zipfile.ZipFile('ne.zip', 'r') as z:
            z.extractall('.')

    world = gpd.read_file(shp_path)
    europe = world[world['CONTINENT'] == 'Europe'].copy()
    europe = europe.merge(inditex_df, left_on='NAME', right_on='Country', how='left')

    fig, ax = plt.subplots(figsize=(12, 8))
    europe.plot(
        column='Nr_Magazine', ax=ax, legend=True, cmap='Blues',
        missing_kwds={'color': 'lightgrey'},
        legend_kwds={'label': 'Numar magazine Inditex (2023)'}
    )
    ax.set_title('Prezenta Inditex (Zara) in Europa — 2023', fontsize=13)
    ax.set_xlim(-25, 50)
    ax.set_ylim(30, 75)
    ax.axis('off')
    st.pyplot(fig)

    st.subheader("Date pe tara")
    st.dataframe(
        inditex_df.sort_values('Nr_Magazine', ascending=False).reset_index(drop=True)
    )
    col1, col2 = st.columns(2)
    col1.metric("Total magazine Europa (2023)",
                f"{inditex_df['Nr_Magazine'].sum():,}")
    col2.metric("Tara lider", "Spania — 1.761 magazine")


elif page == "Clusterizare ":
    st.header("Clusterizare Scikit-learn")

    df_c = df.copy()
    Q1, Q3 = df_c['price'].quantile(0.25), df_c['price'].quantile(0.75)
    IQR = Q3 - Q1
    df_c = df_c[
        (df_c['price'] >= Q1 - 1.5*IQR) & (df_c['price'] <= Q3 + 1.5*IQR)
    ].dropna(subset=['price', 'Sales Volume'])

    X = df_c[['price', 'Sales Volume']].copy()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    st.subheader("6.1 Metoda Cotului")
    wcss = []
    for k in range(2, 9):
        km = KMeans(n_clusters=k, init='k-means++', random_state=42, n_init=10)
        km.fit(X_scaled)
        wcss.append(km.inertia_)

    fig, ax = plt.subplots()
    ax.plot(range(2, 9), wcss, marker='o', color='red')
    ax.set_title('Metoda Cotului')
    ax.set_xlabel('Numar clustere (k)')
    ax.set_ylabel('WCSS')
    ax.grid(True, linestyle='--', alpha=0.4)
    st.pyplot(fig)

    st.subheader("6.2 Silhouette Score")
    sil_rows = []
    for k in range(2, 9):
        km = KMeans(n_clusters=k, init='k-means++', random_state=42, n_init=10)
        preds = km.fit_predict(X_scaled)
        sil_rows.append({
            'k': k,
            'Silhouette Score': round(silhouette_score(X_scaled, preds), 4)
        })
    st.dataframe(pd.DataFrame(sil_rows).set_index('k'))

    st.subheader("6.3 Rezultate clustering")
    k = st.slider("Alege numarul de clustere:", 2, 6, 3)
    km_f = KMeans(n_clusters=k, init='k-means++', random_state=42, n_init=10)
    labels = km_f.fit_predict(X_scaled)
    X_res = X.copy().reset_index(drop=True)
    X_res['Cluster'] = labels

    col1, col2 = st.columns(2)
    col1.metric("Silhouette Score",
                f"{silhouette_score(X_scaled, labels):.4f}")
    col2.metric("WCSS", f"{km_f.inertia_:,.0f}")

    st.write("Medii pe cluster:")
    st.dataframe(X_res.groupby('Cluster').mean().round(2))

    fig2, ax2 = plt.subplots()
    sc = ax2.scatter(
        X_res['price'], X_res['Sales Volume'],
        c=X_res['Cluster'], cmap='Set1',
        alpha=0.6, edgecolors='black', s=30
    )
    ax2.set_xlabel('Pret (USD)')
    ax2.set_ylabel('Volum vanzari')
    ax2.set_title(f'Segmentare produse Zara — KMeans (k={k})')
    plt.colorbar(sc, ax=ax2, label='Cluster')
    st.pyplot(fig2)



elif page == "Regresie Logistica":
    st.header("Regresie Logistica: scikit-learn")
    st.caption("Obiectiv: predictia daca un produs are vanzari mari,peste mediana, sau nu")

    df_c = df.copy()
    Q1, Q3 = df_c['price'].quantile(0.25), df_c['price'].quantile(0.75)
    IQR = Q3 - Q1
    df_c = df_c[
        (df_c['price'] >= Q1 - 1.5*IQR) & (df_c['price'] <= Q3 + 1.5*IQR)
    ].dropna(subset=['price', 'Sales Volume'])

    median_sv = df_c['Sales Volume'].median()
    df_c['High_Sales'] = (df_c['Sales Volume'] > median_sv).astype(int)

    st.subheader("7.1 Variabila tinta")
    st.write(f"Mediana Sales Volume: **{median_sv:.0f}** | "
             f"High_Sales = 1 daca Sales Volume > mediana")
    dist = df_c['High_Sales'].value_counts().rename(
        index={0: 'Vanzari mici (0)', 1: 'Vanzari mari (1)'}
    )
    st.dataframe(dist.rename('Nr produse'))

    le = LabelEncoder()
    df_c['Promotion_enc'] = le.fit_transform(df_c['Promotion'].astype(str))
    df_c['Seasonal_enc'] = le.fit_transform(df_c['Seasonal'].astype(str))
    df_c['Position_enc'] = le.fit_transform(df_c['Product Position'].astype(str))
    df_c['Section_enc'] = le.fit_transform(df_c['section'].astype(str))

    X = df_c[['price', 'Promotion_enc', 'Seasonal_enc',
               'Position_enc', 'Section_enc']]
    y = df_c['High_Sales']

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42
    )
    st.write(f"Train: **{len(X_train)}** produse | Test: **{len(X_test)}** produse")

    model_lr = LogisticRegression(random_state=42, max_iter=1000)
    model_lr.fit(X_train, y_train)
    y_pred = model_lr.predict(X_test)
    y_prob = model_lr.predict_proba(X_test)[:, 1]

    st.subheader("7.2 Raport de clasificare")
    report = classification_report(y_test, y_pred, output_dict=True)
    st.dataframe(pd.DataFrame(report).T.round(3))

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("7.3 Matricea de confuzie")
        fig1, ax1 = plt.subplots()
        cm = confusion_matrix(y_test, y_pred)
        disp = ConfusionMatrixDisplay(
            confusion_matrix=cm,
            display_labels=['Vanzari mici', 'Vanzari mari']
        )
        disp.plot(ax=ax1, colorbar=False, cmap='Blues')
        ax1.set_title('Matrice de confuzie')
        st.pyplot(fig1)

    with col2:
        st.subheader("7.4 Curba ROC")
        auc = roc_auc_score(y_test, y_prob)
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        fig2, ax2 = plt.subplots()
        ax2.plot(fpr, tpr, color='steelblue', linewidth=2,
                 label=f'AUC = {auc:.4f}')
        ax2.plot([0, 1], [0, 1], 'r--', linewidth=1)
        ax2.set_xlabel('False Positive Rate')
        ax2.set_ylabel('True Positive Rate')
        ax2.set_title('Curba ROC')
        ax2.legend()
        st.pyplot(fig2)

    st.subheader("7.5 Coeficientii modelului")
    coef_df = pd.DataFrame({
        'Variabila': ['price', 'Promotion_enc', 'Seasonal_enc',
                      'Position_enc', 'Section_enc'],
        'Coeficient': model_lr.coef_[0].round(4)
    }).sort_values('Coeficient', ascending=False)
    st.dataframe(coef_df)

    col1, col2 = st.columns(2)
    col1.metric("Acuratete (Accuracy)",
                f"{(y_pred == y_test).mean():.4f}")
    col2.metric("AUC-ROC", f"{auc:.4f}")



elif page == "Regresie Multipla":
    st.header("Regresie Multipla: statsmodels")
    st.caption("Obiectiv: identificarea factorilor care influenteaza volumul vanzarilor")

    df_c = df.copy()
    Q1, Q3 = df_c['price'].quantile(0.25), df_c['price'].quantile(0.75)
    IQR = Q3 - Q1
    df_c = df_c[
        (df_c['price'] >= Q1 - 1.5*IQR) & (df_c['price'] <= Q3 + 1.5*IQR)
    ].dropna(subset=['price', 'Sales Volume'])

    le = LabelEncoder()
    df_c['Promotion_enc'] = le.fit_transform(df_c['Promotion'].astype(str))
    df_c['Seasonal_enc'] = le.fit_transform(df_c['Seasonal'].astype(str))
    df_c['Position_enc'] = le.fit_transform(df_c['Product Position'].astype(str))
    df_c['Section_enc'] = le.fit_transform(df_c['section'].astype(str))

    X = sm.add_constant(df_c[['price', 'Promotion_enc', 'Seasonal_enc',
                               'Position_enc', 'Section_enc']])
    y = df_c['Sales Volume']
    model = sm.OLS(y, X).fit()

    st.subheader("8.1 Rezumatul modelului OLS")
    st.text(model.summary().as_text())

    st.subheader("8.2 Coeficienti si semnificatie statistica")
    coef_df = pd.DataFrame({
        'Variabila': model.params.index,
        'Coeficient': model.params.values.round(2),
        'p-value': model.pvalues.values.round(4),
        'Semnificativ (p<0.05)': model.pvalues.values < 0.05
    })
    st.dataframe(coef_df)

    col1, col2 = st.columns(2)
    col1.metric("R²", f"{model.rsquared:.4f}")
    col2.metric("R² Ajustat", f"{model.rsquared_adj:.4f}")

    st.subheader("8.3 Valori reale vs. prezise")
    fig, ax = plt.subplots()
    ax.scatter(y.values, model.fittedvalues,
               alpha=0.4, edgecolors='black', s=20)
    ax.plot([y.min(), y.max()], [y.min(), y.max()], 'r--', linewidth=1.5)
    ax.set_xlabel('Volum real vanzari')
    ax.set_ylabel('Volum prezis')
    ax.set_title('Valori reale vs. prezise — Sales Volume')
    st.pyplot(fig)