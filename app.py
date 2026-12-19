# -*- coding: utf-8 -*-
"""Total Rewards Analytics — 총보상이론 기반 근로환경 만족도 예측.
실행: streamlit run app.py
데이터: 제7차(2023) 근로환경조사 원시 CSV를 app.py 옆에 두거나 앱에서 업로드.
"""
import hashlib
import hmac
import io
import os
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, roc_curve, confusion_matrix)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, plot_tree

# 공통 설정 및 디자인: Galaxy Blue
st.set_page_config(page_title="Total Rewards Analytics", page_icon="📊",
                   layout="wide", initial_sidebar_state="expanded")
SEED = 42
GALAXY, PLANET, UNIVERSE = "#081F5C", "#334EAC", "#7096D1"
VENUS, SKY, METEOR, MILKY = "#BAD6EB", "#D0E3FF", "#F7F2EB", "#FFF9F0"
SAT, DIS = PLANET, VENUS
MODEL_COLORS = [GALAXY, UNIVERSE, "#A7BADF"]
CLASS_COLORS = {"만족": SAT, "불만족": DIS}
PAGES = ["🏠 메인 및 데이터 준비", "🔍 데이터 탐색", "⚙️ 데이터 전처리",
         "📋 변수 선정 및 분할", "🔧 예측모형 개발", "📈 모형 성능 비교", "🧪 시뮬레이션"]
MODEL_NAMES = ["Logistic Regression", "Decision Tree", "MLP"]
METRICS = ["Accuracy", "Precision", "Recall", "F1-score", "AUC"]
SOURCE = "https://oshri.kosha.or.kr/oshri/researchField/workingEnvironmentSurvey.do"

st.markdown(f"""
<style>
.stApp {{background: {MILKY}; color:{GALAXY};}}
.stApp [data-testid="stHeader"] {{background:{MILKY};}}
[data-testid="stSidebar"] {{background:{GALAXY};}}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h2,
[data-testid="stSidebar"] [data-testid="stRadio"] label,
[data-testid="stSidebar"] [data-testid="stRadio"] label p,
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {{color:#FFFFFF;}}
[data-testid="stSidebar"] [data-testid="stRadio"] label {{
  padding:.48rem .65rem;border-radius:8px;margin:.15rem 0;width:100%;}}
[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {{
  background:{PLANET};}}
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {{background:#29467E;}}
.block-container {{max-width:1440px;padding-top:2.4rem;padding-bottom:4rem;}}
h1,h2,h3 {{color:{GALAXY};letter-spacing:-.025em;}}
.hero {{background:linear-gradient(110deg,{GALAXY} 0%,{PLANET} 64%,#5274BA 100%);
 border-radius:18px;padding:1.8rem 2rem;color:white;margin:0 0 1.4rem;
 box-shadow:0 9px 26px #081f5c16;}}
.hero h1 {{color:white!important;font-size:clamp(1.65rem,3vw,2.65rem);margin:0 0 .4rem;}}
.hero p {{color:#F1F5FF!important;font-size:1rem;margin:0;line-height:1.6;}}
[data-testid="stMetric"] {{background:white;border:1px solid #DCE4F0;border-radius:13px;
 padding:1rem;min-height:105px;box-shadow:0 3px 10px #081f5c08;}}
[data-testid="stMetricValue"] {{color:{GALAXY};font-weight:700;}}
[data-testid="stVerticalBlockBorderWrapper"] {{border-color:#DCE4F0;border-radius:12px;}}
.stButton button[kind="primary"], .stFormSubmitButton button[kind="primary"] {{
 background:{PLANET};color:white;border-color:{PLANET};border-radius:8px;
 font-weight:600;min-height:2.6rem;}}
.stButton button[kind="primary"]:hover,.stFormSubmitButton button[kind="primary"]:hover {{
 background:{GALAXY};border-color:{GALAXY};color:white;}}
[data-testid="stTabs"] button[aria-selected="true"] {{color:{PLANET};font-weight:700;}}
[data-testid="stSidebar"] button {{background:#FFFFFF;color:{GALAXY};border-radius:8px;}}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {{opacity:.9;}}
/* 사이드바 버튼 텍스트 색상 */
[data-testid="stSidebar"] button,
[data-testid="stSidebar"] button p,
[data-testid="stSidebar"] button span {{
    color: #081F5C !important;
    font-weight: 600;
}}

/* 사이드바 버튼 텍스트 색상 */
[data-testid="stSidebar"] button,
[data-testid="stSidebar"] button p,
[data-testid="stSidebar"] button span {{
    color: #081F5C !important;
    font-weight: 600;
}}

/* 사이드바 버튼 배경색 */
[data-testid="stSidebar"] button {{
    background-color: #FFFFFF !important;
    border: 1px solid #D0E3FF;
    border-radius: 8px;
}}

/* 사이드바 상태 표시 박스 */
[data-testid="stSidebar"] [data-testid="stAlert"],
[data-testid="stSidebar"] [data-testid="stAlertContainer"],
[data-testid="stSidebar"] [data-testid="stAlert"] [data-baseweb="notification"] {{
    background-color: #D0E3FF !important;
    border-radius: 8px !important;
    overflow: hidden;
}}

/* 사이드바 상태 표시 텍스트 색상 및 정렬 */
[data-testid="stSidebar"] [data-testid="stAlert"] p {{
    color: #081F5C !important;
    font-weight: 600;
    text-align: center;
}}

/* 로그아웃 버튼 디자인 */
[data-testid="stSidebar"] .st-key-logout_btn button {{
    background-color: #FF0000 !important;
    border-color: #FF0000 !important;
    color: #FFFFFF !important;
}}

[data-testid="stSidebar"] .st-key-logout_btn button p,
[data-testid="stSidebar"] .st-key-logout_btn button span {{
    color: #FFFFFF !important;
    font-weight: 600;
}}

/* 마우스를 올렸을 때 */
[data-testid="stSidebar"] .st-key-logout_btn button:hover {{
    background-color: #CC0000 !important;
}}

/* 사이드바 파일 업로드 영역 */
[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {{
    background-color: #D0E3FF !important;
    border: 1px dashed #7096D1;
    border-radius: 8px;
}}

/* 파일 업로드 영역 내부 글자색 */
[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] p,
[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] span,
[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] small {{
    color: #081F5C !important;
}}

/* 파일 업로드 버튼 */
[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button {{
    background-color: #FFFFFF !important;
    color: #081F5C !important;
    border-radius: 8px;
}}
/* 총보상 분류 카드 디자인 */
[class*="st-key-reward_card_"] {{
    background-color: #FFFFFF !important;
    border-radius: 12px !important;
    box-shadow: 0 3px 10px #081F5C08;
}}
</style>
""", unsafe_allow_html=True)

# 분석 변수 및 조사표 응답 코드
FEATURES = ["earning1_r","income_pos6","income_pos7","income_pos8","income_pos10",
            "wtime_r","wtime_arr1","wtime_private","emp_tra1","emp_tra3","emp_comp_ass1","wsituation11"]
SELECTED = ["earning1_r","income_pos6","income_pos7","income_pos10","wtime_r",
            "wtime_arr1","emp_tra1","emp_comp_ass1"]
NUM = ["earning1_r","wtime_r"]
BIN = ["income_pos6","income_pos7","income_pos8","income_pos10","emp_tra1","emp_tra3"]
ORD = ["wtime_private","emp_comp_ass1","wsituation11"]
CAT = BIN + ["wtime_arr1"] + ORD
REQUIRED = ["emp_type","satisfaction"] + FEATURES
LABELS = {"earning1_r":"월평균 실수령 소득","income_pos6":"개인성과급",
          "income_pos7":"기업성과급","income_pos8":"정기 상여금","income_pos10":"기타 혜택(복리후생)",
          "wtime_r":"주당 실제 근로시간","wtime_arr1":"근무시간 결정 방식",
          "wtime_private":"개인 용무 시간 확보","emp_tra1":"사업주 제공 교육훈련",
          "emp_tra3":"현장 직무교육(OJT)","emp_comp_ass1":"성과에 대한 인정·칭찬",
          "wsituation11":"직장에서의 공정한 대우","Y":"근로환경 만족도"}
QUESTIONS = dict(zip(FEATURES,["Q82","Q18.F","Q18.G","Q18.H","Q18.J","Q84.A","Q61",
                               "Q64","Q26.A","Q26.C","Q22.A","Q48.F"]))
GROUPS = {**dict.fromkeys(FEATURES[:5],"금전적 보상"),
          **dict.fromkeys(["wtime_r","wtime_arr1","wtime_private"],"일과 삶의 균형"),
          **dict.fromkeys(["emp_tra1","emp_tra3"],"성장 및 개발"),
          **dict.fromkeys(["emp_comp_ass1","wsituation11"],"비금전적 보상")}
SCHEDULE = {1:"회사 결정",2:"정해진 시간 중 선택",3:"범위 내 자율 결정",4:"자유롭게 결정"}
RECOGNITION = {1:"매우 그렇다",2:"그렇다",3:"보통이다",4:"그렇지 않다",5:"전혀 그렇지 않다",7:"해당 없음"}
CODES = {**{x:{0:"없음",1:"있음"} for x in BIN}, "wtime_arr1":SCHEDULE,
         "wtime_private":{1:"매우 쉽다",2:"비교적 쉽다",3:"비교적 어렵다",4:"매우 어렵다"},
         "emp_comp_ass1":RECOGNITION,
         "wsituation11":{1:"항상 그렇다",2:"대부분 그렇다",3:"가끔 그렇다",
                         4:"별로 그렇지 않다",5:"전혀 그렇지 않다",7:"해당 없음"},
         "Y":{0:"만족",1:"불만족"}}
DEFAULTS = {"Logistic Regression":{"max_iter":2000,"C":1.0},
            "Decision Tree":{"max_depth":4,"min_samples_leaf":10},
            "MLP":{"hidden_layer_sizes":(10,), "activation":"logistic","max_iter":1000,
                   "learning_rate_init":0.01}}

def section(title, desc=""):
    st.header(title)
    if desc:
        st.caption(desc)

def page_title(title, desc):
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{desc}</p></div>',
                unsafe_allow_html=True)

def csv_button(label, frame, filename, key):
    st.download_button(label, frame.to_csv(index=False).encode("utf-8-sig"),
                       file_name=filename, mime="text/csv", key=key)

def show_df(df):
    st.dataframe(df, hide_index=True, use_container_width=True)

def figure(fig, key, height=340):
    fig.update_layout(template="plotly_white", height=height, font=dict(color=GALAXY,size=13),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="white",
                      margin=dict(l=18,r=18,t=48,b=30),
                      legend=dict(orientation="h",y=-0.18))
    fig.update_xaxes(showgrid=False, automargin=True)
    fig.update_yaxes(gridcolor="#E8EDF6", automargin=True)
    st.plotly_chart(fig, use_container_width=True, key=key, config={"displaylogo":False})

def decoded(data):
    out = data.copy()
    for col, mapping in CODES.items():
        if col in out:
            out[col] = out[col].map(mapping).fillna("결측")
    return out.rename(columns=LABELS)

def variable_table(features=FEATURES):
    return pd.DataFrame([{"변수명":c,"변수 설명":LABELS[c],"총보상 구성":GROUPS[c],
                          "문항":QUESTIONS[c],"최종 선정":"✓" if c in SELECTED else "—",
                          "척도":"연속형" if c in NUM else "이진형" if c in BIN else
                                 "서열형" if c in ORD else "명목형"} for c in features])

# 비밀번호 인증: Streamlit Secrets 우선 적용, 로컬 기본값 kmis
def authenticate():
    try:
        password = str(st.secrets.get("app_password", os.getenv("APP_PASSWORD", "kmis")))
    except Exception:
        password = os.getenv("APP_PASSWORD", "kmis")
    if st.session_state.get("authenticated", False):
        return
    left, middle, right = st.columns([1,2,1])
    with middle:
        page_title("Total Rewards Analytics","총보상이론 기반 근로환경 만족도 예측")
        with st.form("login"):
            supplied = st.text_input("접속 비밀번호", type="password")
            submitted = st.form_submit_button("🔐 입장하기", type="primary", use_container_width=True)
        if submitted:
            if hmac.compare_digest(supplied.encode(), password.encode()):
                st.session_state["authenticated"] = True
                st.rerun()
            else:
                st.error("비밀번호가 일치하지 않습니다.")
        st.caption("2023년 제7차 근로환경조사 기반 분석 시스템")
    st.stop()

# STEP 1. 원본의 특수 탭 구분자 및 일반 CSV 모두 지원
def parse_row(line):
    line = line.rstrip("\r\n")
    if line.startswith('"'):
        line = re.sub(r'",*$', "", line[1:])
    return line.split("\t")

@st.cache_data(show_spinner=False)
def prepare_data(contents):
    # 원본 데이터 파일 인코딩과 열 구분 방식 판별
    for encoding in ("utf-8-sig","cp949"):
        try:
            text = contents.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    else:
        raise ValueError("파일 인코딩을 읽을 수 없습니다. UTF-8 또는 CP949 CSV를 사용하세요.")
    lines = io.StringIO(text)
    header = next(lines, "")
    if "\t" in header:
        columns = parse_row(header)
        absent = set(REQUIRED)-set(columns)
        if absent:
            raise ValueError("필수 변수 누락: "+", ".join(sorted(absent)))
        positions = [columns.index(c) for c in REQUIRED]
        records, bad = [], 0
        for line in lines:
            row = parse_row(line)
            if len(row)!=len(columns):
                bad += 1
            else:
                records.append([row[i] for i in positions])
        raw = pd.DataFrame(records, columns=REQUIRED)
        raw_columns, raw_rows = len(columns), len(raw)+bad
    else:
        # 정상적인 쉼표 구분 원본 CSV도 읽기
        all_cols = pd.read_csv(io.StringIO(text), nrows=0).columns
        missing = set(REQUIRED)-set(all_cols)
        if missing:
            raise ValueError("제7차 원시자료의 필수 열이 없습니다: "+", ".join(sorted(missing)))
        raw = pd.read_csv(io.StringIO(text), usecols=REQUIRED, low_memory=False)
        raw_columns, raw_rows, bad = len(all_cols), len(raw), 0
    raw = raw.apply(pd.to_numeric, errors="coerce")
    employee = raw[raw["emp_type"]==3]
    valid = employee[employee["satisfaction"].isin([1,2,3,4])].copy()
    valid["Y"] = valid["satisfaction"].map({1:0,2:0,3:1,4:1}).astype(int)
    full = valid[FEATURES+["Y"]].copy()
    # 설문 특수 응답 코드를 정리 (노트북과 동일)
    full["earning1_r"] = full["earning1_r"].replace([8888,9999],np.nan)
    full["wtime_r"] = full["wtime_r"].replace([888,999],np.nan)
    for c in BIN:
        full[c] = full[c].map({1:1.0,2:0.0})
    for c in ["wtime_arr1","wtime_private"]:
        full[c] = full[c].where(full[c].isin([1,2,3,4]))
    for c in ["emp_comp_ass1","wsituation11"]:
        full[c] = full[c].where(full[c].isin([1,2,3,4,5,7]))
    counts = full["Y"].value_counts()
    if min(counts.get(0,0),counts.get(1,0))<1500:
        raise ValueError("만족·불만족 각각 1,500개 이상인 원본 데이터가 필요합니다.")
    sample = pd.concat([full[full.Y==i].sample(1500,random_state=SEED) for i in [0,1]])
    sample = sample.sample(frac=1,random_state=SEED).reset_index(drop=True)
    if sample[SELECTED].notna().sum().min()==0:
        raise ValueError("최종 독립변수 중 유효 응답이 전혀 없는 열이 있습니다.")
    info = {"raw_rows":raw_rows,"raw_columns":raw_columns,"bad":bad,
            "read_rows":len(raw),"employee_rows":len(employee),"valid_rows":len(full)}
    return full, sample, info

def locate_csv():
    base = Path(__file__).resolve().parent
    for folder in [base,base/"data",base/"upload",base.parent/"upload"]:
        for name in ["kwcs.csv","2023년 제7차 근로환경조사 원시자료.csv"]:
            candidate = folder/name
            if candidate.is_file():
                return candidate
        if folder.is_dir():
            for p in folder.glob("*.csv"):
                if "근로환경조사" in unicodedata.normalize("NFC",p.name) and "원시자료" in unicodedata.normalize("NFC",p.name):
                    return p
    return None

# STEP 3~5. 전처리, 고정된 평가 표본, 모형 학습
def make_preprocessor(features):
    continuous = [c for c in features if c in NUM]
    categories = [c for c in features if c in CAT]
    return ColumnTransformer([
        ("numeric",Pipeline([("missing",SimpleImputer(strategy="median")),
                             ("scaler",StandardScaler())]),continuous),
        ("categorical",Pipeline([("missing",SimpleImputer(strategy="most_frequent")),
                                 ("encoder",OneHotEncoder(handle_unknown="ignore",sparse_output=False))]),categories)
    ])

def split_data(sample):
    return train_test_split(sample[SELECTED],sample["Y"],test_size=.2,random_state=SEED,stratify=sample["Y"])

def fit_model(name, params, x_train, y_train):
    if name=="Logistic Regression":
        estimator = LogisticRegression(**params,random_state=SEED)
    elif name=="Decision Tree":
        estimator = DecisionTreeClassifier(**params,random_state=SEED)
    else:
        estimator = MLPClassifier(**params,early_stopping=True,random_state=SEED)
    model = Pipeline([("preprocess",make_preprocessor(SELECTED)),("model",estimator)])
    model.fit(x_train,y_train)
    return model

def train_one(name,params,split):
    x_train,_,y_train,_ = split
    model = fit_model(name,params,x_train,y_train)
    st.session_state["models"][name] = model
    st.session_state["model_params"][name] = dict(params)
    st.session_state.pop("scenario_result",None)

def ensure_models(split):
    missing = [name for name in MODEL_NAMES if name not in st.session_state["models"]]
    if missing:
        with st.spinner("기본 설정으로 예측모형을 학습하는 중입니다…"):
            for name in missing:
                train_one(name,DEFAULTS[name],split)
    return st.session_state["models"]

def probability(model, x):
    index = list(model.classes_).index(1)
    return model.predict_proba(x)[:,index]

def evaluate_models(models,split):
    x_train,x_test,y_train,y_test = split
    rows = []
    for name in MODEL_NAMES:
        model=models[name]
        for dataset,x,y in [("Train",x_train,y_train),("Test",x_test,y_test)]:
            pred=model.predict(x)
            prob=probability(model,x)
            rows.append({"Model":name,"Dataset":dataset,"Accuracy":accuracy_score(y,pred),
                         "Precision":precision_score(y,pred,pos_label=1,zero_division=0),
                         "Recall":recall_score(y,pred,pos_label=1,zero_division=0),
                         "F1-score":f1_score(y,pred,pos_label=1,zero_division=0),
                         "AUC":roc_auc_score(y,prob)})
    return pd.DataFrame(rows)

def tree_importance(model):
    encoder=model.named_steps["preprocess"].named_transformers_["categorical"].named_steps["encoder"]
    continuous=[c for c in SELECTED if c in NUM]
    cats=[c for c in SELECTED if c in CAT]
    names=continuous+[c for c,values in zip(cats,encoder.categories_) for _ in values]
    values=model.named_steps["model"].feature_importances_
    return pd.Series(values,index=names).groupby(level=0).sum().sort_values(ascending=False)

# PAGE 1. 메인 및 데이터 준비
def home(full,sample,info,filename):
    page_title("Total Rewards Analytics","총보상이론 기반 근로환경 만족도 예측 · 2023년 제7차 근로환경조사")
    cols=st.columns(4)
    for col,(label,value) in zip(cols,[("정상 원본 관측치",info["read_rows"]),("유효 임금근로자 응답",len(full)),
                                      ("균형 분석 표본",len(sample)),("독립변수 후보",len(FEATURES))]):
        col.metric(label,f"{value:,}개" if label=="독립변수 후보" else f"{value:,}")
    section("📌 분석 목적")
    st.markdown(
        "**총보상 이론**은 근로자가 기업에서 얻는 보상을 단순히 임금이나 성과급과 같은 금전적 보상으로 한정하지 않고, "
        "근로자가 조직에 소속되어 얻는 모든 금전적·비금전적 보상의 총합으로 이해하는 인적자원관리 관점입니다. "
        "즉, 근로자의 만족도와 동기부여를 높이기 위해서는 전통적 개념의 급여뿐만 아니라 "
        "복리후생, 교육·개발, 근무환경 등을 종합적으로 고려해야 한다는 것입니다.\n\n"
        "본 시스템은 인적자원관리의 총보상 이론과 데이터 마이닝을 결합하여 "
        "기업의 데이터 기반 보상정책 수립을 지원합니다."
    )
    section("📂 데이터 준비")
    st.caption(f"사용 데이터: {filename} · 원본 {info['raw_columns']:,}개 열 · 총 {info['raw_rows']:,}개 행 · "
               f"형식 불일치 제외 {info['bad']:,}개 · 임금근로자 {info['employee_rows']:,}명")
    a,b=st.columns([1,1])
    with a:
        with st.container(border=True):
            st.subheader("표본 추출 전후")
            fig=go.Figure()
            for y,label,color in [(0,"만족",SAT),(1,"불만족",DIS)]:
                counts=[(d.Y==y).sum() for d in [full,sample]]
                shares=[100*n/len(d) for n,d in zip(counts,[full,sample])]
                fig.add_bar(name=label,y=["전체 유효 응답","균형 분석 표본"],x=shares,orientation="h",
                            marker_color=color,text=[f"{v:.2f}%" for v in shares],textposition="inside",
                            textfont=dict(color="white" if y==0 else GALAXY),
                            customdata=counts,hovertemplate="%{y}<br>%{customdata:,}명 (%{x:.2f}%)<extra></extra>")
            fig.update_layout(barmode="stack",xaxis_range=[0,100],yaxis_autorange="reversed")
            fig.update_xaxes(ticksuffix="%")
            figure(fig,"sample_distribution",280)
            st.caption("만족·불만족 각각 1,500개를 난수 42로 추출합니다. 전체 유효 표본 비율은 조사 가중치를 적용하지 않았습니다.")
    with b:
        with st.container(border=True):
            st.subheader("데이터 미리보기")
            show_df(decoded(sample.head(8))[["월평균 실수령 소득","주당 실제 근로시간","사업주 제공 교육훈련","근로환경 만족도"]])
            st.caption("소득 단위: 만원 / 근로시간: 시간·주")
    section("📋 독립변수 후보 12개")
    show_df(variable_table())
    st.info("종속변수 Y: 만족=0(원 응답 1·2), 불만족=1(원 응답 3·4). 무응답 및 거절은 제외합니다.")
    csv_button("⬇️ 균형 분석 데이터 CSV (원 코드)",sample,"kwcs_sample_3000.csv","sample_dl")
    with st.expander("데이터 출처 및 이용 안내"):
        st.markdown(f"[제7차 근로환경조사(2023), 산업안전보건연구원]({SOURCE})")
        st.write(
            "본 연구는 산업안전보건연구원 안전보건정책연구실로부터 근로환경조사 원시자료를 "
            "제공받아 수행한 것으로 이 자리를 빌려 산업안전보건연구원에 감사의 마음을 표합니다. "
            "또한 본 연구의 내용은 연구자의 개인적 견해이며, "
            "산업안전보건연구원의 공식적 견해와 다를 수도 있음을 알려 드립니다."
        )
        st.caption("자료의 재배포 및 산출물 등록은 원시자료 제공·활용 지침을 확인하세요. 개인 식별 정보는 사용하지 않습니다.")

# PAGE 2. 데이터 탐색 및 시각화
def categorical_chart(data,c,rate=False):
    tmp=data[[c,"Y"]].dropna().copy()
    labels=list(CODES[c].values())
    tmp["응답"]=tmp[c].map(CODES[c])
    if rate:
        group=tmp.groupby("응답",observed=True)["Y"].agg(["mean","size"]).reindex(labels).dropna()
        group["만족률(%)"]=100*(1-group["mean"])
        fig=px.bar(group.reset_index(),x="응답",y="만족률(%)",color_discrete_sequence=[PLANET],
                   custom_data=["size"],title=LABELS[c])
        fig.update_traces(hovertemplate="%{x}<br>만족률 %{y:.1f}%<br>응답수 %{customdata[0]}<extra></extra>")
        fig.update_yaxes(range=[0,100])
    else:
        tmp["만족도"]=tmp.Y.map(CODES["Y"])
        group=tmp.groupby(["응답","만족도"],observed=True).size().rename("빈도").reset_index()
        fig=px.bar(group,x="응답",y="빈도",color="만족도",color_discrete_map=CLASS_COLORS,
                   barmode="group",category_orders={"응답":labels,"만족도":["만족","불만족"]},title=LABELS[c])
    return fig

def exploration(full,sample):
    page_title("🔍 데이터 탐색 및 시각화","변수의 특성과 근로환경 만족도 간의 관계를 탐색합니다.")
    tabs=st.tabs(["기본 정보","Histogram","Box Plot","Scatter Plot","Bar Chart","Line Chart","Heatmap"])
    with tabs[0]:
        cols=st.columns(4)
        for col,(label,value) in zip(cols,[("행 수",len(sample)),("열 수",sample.shape[1]),
                                           ("결측치 수",int(sample.isna().sum().sum())),("동일 응답 행",int(sample.duplicated().sum()))]):
            col.metric(label,f"{value:,}")
        summary=pd.DataFrame({"변수":sample.columns,"설명":[LABELS[c] for c in sample.columns],
                              "자료형":[str(sample[c].dtype) for c in sample.columns],
                              "결측치":sample.isna().sum().values,
                              "결측률(%)":sample.isna().mean().mul(100).round(2).values,
                              "고유값":sample.nunique().values})
        show_df(summary)
        st.caption("선택 변수의 응답이 같더라도 다른 조사 대상자일 수 있으므로 중복 행을 제거하지 않습니다.")
        st.subheader("연속형 변수 기술통계량")
        show_df(sample[NUM].describe().T.rename(index=LABELS).reset_index().round(2))
    with tabs[1]:
        st.caption("균형 표본의 연속형 변수 분포입니다.")
        for col,c in zip(st.columns(2),NUM):
            with col:
                fig=px.histogram(sample,x=c,nbins=25,title=LABELS[c],color_discrete_sequence=[PLANET])
                fig.update_xaxes(title="만원" if c==NUM[0] else "시간/주")
                fig.update_yaxes(title="빈도")
                figure(fig,f"hist_{c}")
    with tabs[2]:
        temp=sample.assign(만족도=sample.Y.map(CODES["Y"]))
        for col,c in zip(st.columns(2),NUM):
            with col:
                fig=px.box(temp,x="만족도",y=c,color="만족도",color_discrete_map=CLASS_COLORS,
                           category_orders={"만족도":["만족","불만족"]},title=LABELS[c])
                fig.update_yaxes(title="만원" if c==NUM[0] else "시간/주")
                figure(fig,f"box_{c}")
    with tabs[3]:
        temp=sample.assign(만족도=sample.Y.map(CODES["Y"]))
        fig=px.scatter(temp,x=NUM[0],y=NUM[1],color="만족도",symbol="만족도",opacity=.5,
                       color_discrete_map=CLASS_COLORS,labels={NUM[0]:"월 실수령 소득(만원)",NUM[1]:"주당 근로시간(시간)"})
        figure(fig,"scatter",490)
    with tabs[4]:
        st.caption("빈도는 3,000개 균형 표본, 만족률은 전체 유효 응답(비가중)을 사용합니다.")
        view=st.radio("표시할 그래프",["만족·불만족 빈도","전체 유효 응답 만족률"],horizontal=True,key="bar_view")
        for i in range(0,len(CAT),2):
            for col,c in zip(st.columns(2),CAT[i:i+2]):
                with col:
                    figure(categorical_chart(full if view.endswith("만족률") else sample,c,view.endswith("만족률")),
                           f"bar_{c}",320)
    with tabs[5]:
        st.caption("전체 유효 응답의 구간별 비가중 만족률입니다. 그래프에 마우스를 올리면 표본 수도 확인됩니다.")
        bins={NUM[0]:[0,200,300,400,500,np.inf],NUM[1]:[0,20,35,40,48,60,np.inf]}
        names={NUM[0]:["200 미만","200–299","300–399","400–499","500 이상"],
               NUM[1]:["20 미만","20–34","35–39","40–47","48–59","60 이상"]}
        for col,c in zip(st.columns(2),NUM):
            group=pd.cut(full[c],bins[c],labels=names[c],right=False,include_lowest=True)
            rates=full.groupby(group,observed=True)["Y"].agg(["mean","size"]).reset_index()
            rates["만족률(%)"]=100*(1-rates["mean"])
            with col:
                fig=px.line(rates,x=c,y="만족률(%)",markers=True,title=LABELS[c],custom_data=["size"],
                            color_discrete_sequence=[PLANET])
                fig.update_traces(hovertemplate="%{x}<br>만족률 %{y:.1f}%<br>n=%{customdata[0]}<extra></extra>")
                fig.update_yaxes(range=[0,100])
                figure(fig,f"line_{c}")
    with tabs[6]:
        st.caption("Spearman 상관관계: 명목형 근무시간 결정 방식과 인정·공정성의 해당 없음(7)은 제외합니다. "
                   "응답 코드 방향을 확인해 해석하세요.")
        corr=sample[NUM+BIN+ORD+["Y"]].copy()
        corr[["emp_comp_ass1","wsituation11"]]=corr[["emp_comp_ass1","wsituation11"]].replace(7,np.nan)
        corr=corr.corr(method="spearman").rename(index=LABELS,columns=LABELS)
        fig=go.Figure(go.Heatmap(z=corr.values,x=corr.columns,y=corr.index,zmin=-1,zmax=1,
                     colorscale=[[0,"#7096D1"],[.5,"#FFF9F0"],[1,GALAXY]],
                     text=corr.round(2).astype(str).values,texttemplate="%{text}",colorbar=dict(title="ρ")))
        fig.update_yaxes(autorange="reversed")
        figure(fig,"spearman",670)

# PAGE 3. 데이터 전처리
def preprocessing(sample,split):
    page_title("⚙️ 데이터 전처리","문항의 응답 특성을 반영한 처리 기준과 변환 결과를 확인합니다.")
    tabs=st.tabs(["결측치 처리","이상치 탐색","응답 코드","인코딩","표준화"])
    x_train,x_test,_,_=split
    pre=make_preprocessor(SELECTED)
    pre.fit(x_train)
    with tabs[0]:
        missing=pd.DataFrame({"변수":[LABELS[c] for c in FEATURES],
                              "결측치":sample[FEATURES].isna().sum().values,
                              "결측률(%)":sample[FEATURES].isna().mean().mul(100).round(2).values,
                              "처리":["중앙값 대체" if c in NUM else "최빈값 대체" for c in FEATURES]})
        show_df(missing)
        figure(px.bar(missing.sort_values("결측치"),x="결측치",y="변수",orientation="h",color_discrete_sequence=[PLANET]),"missing",410)
        st.info("대체값은 학습용 데이터에서만 계산하며 평가용 데이터에 동일한 기준을 적용합니다.")
        num=pre.named_transformers_["numeric"].named_steps["missing"].statistics_
        cats=pre.named_transformers_["categorical"].named_steps["missing"].statistics_
        nc=[c for c in SELECTED if c in NUM]; cc=[c for c in SELECTED if c in CAT]
        show_df(pd.DataFrame({"최종 선정 변수":[LABELS[c] for c in nc+cc],"학습 표본 대체값":list(num)+list(cats)}))
    with tabs[1]:
        rows=[]
        for col,c in zip(st.columns(2),NUM):
            q1,q3=sample[c].quantile([.25,.75]); iqr=q3-q1
            lo,hi=q1-1.5*iqr,q3+1.5*iqr
            rows.append([LABELS[c],q1,q3,iqr,lo,hi,int(((sample[c]<lo)|(sample[c]>hi)).sum())])
            with col:
                figure(px.box(sample,y=c,title=LABELS[c],color_discrete_sequence=[PLANET]),f"out_{c}")
        show_df(pd.DataFrame(rows,columns=["변수","Q1","Q3","IQR","하한","상한","후보 수"]).round(2))
        st.info("IQR 이상치 후보는 정상적인 고소득·장시간·단시간 응답일 수 있으므로 자동 삭제하지 않습니다.")
    with tabs[2]:
        show_df(pd.DataFrame([
            ["종속변수 Q78","1·2 → 만족(0), 3·4 → 불만족(1)"],
            ["소득 / 근로시간","8888·9999 / 888·999 → 결측"],
            ["성과급·교육훈련 등","1 → 있음(1), 2 → 없음(0), 기타 → 결측"],
            ["근무시간 결정·개인 용무","1~4 유지, 기타 → 결측"],
            ["인정 및 공정한 대우","1~5 및 해당 없음(7) 유지, 기타 → 결측"]
        ],columns=["항목","처리 기준"]))
        st.caption("변수별 코드는 원래 문항과 자료이용설명서에 근거합니다.")
    with tabs[3]:
        st.write("범주형 변수는 One-Hot Encoding으로 변환합니다. 새로운 범주는 오류 없이 처리하도록 설정합니다.")
        transformed=pre.transform(x_train.head(8))
        st.metric("최종 인코딩 후 입력 열",transformed.shape[1])
        show_df(pd.DataFrame(transformed,columns=pre.get_feature_names_out()).round(3))
        st.caption("학습용 표본의 예시이며 실제 모형 학습 시 Pipeline 내부에서 다시 적합합니다.")
    with tabs[4]:
        scaler=pre.named_transformers_["numeric"].named_steps["scaler"]
        names=[LABELS[c] for c in SELECTED if c in NUM]
        show_df(pd.DataFrame({"변수":names,"학습 평균":scaler.mean_,"학습 표준편차":scaler.scale_}).round(3))
        st.info("표준화는 (값 − 학습 평균) / 학습 표준편차로 계산합니다. 평가 표본 통계량을 사용하지 않습니다.")
    with st.expander("최종 전처리 데이터 다운로드"):
        names=pre.get_feature_names_out()
        for name,x,y,col in [("train",x_train,split[2],st.container()),("test",x_test,split[3],st.container())]:
            df=pd.DataFrame(pre.transform(x),columns=names)
            df["Y"]=y.to_numpy()
            with col: csv_button(f"⬇️ {name} 전처리 데이터",df,f"kwcs_{name}_processed.csv",f"pre_{name}_dl")

# PAGE 4. 변수 선정 및 분할
def partition(sample,split):
    page_title("📋 변수 선정 및 데이터 분할","총보상이론에 기반해 최종 8개 변수를 선정하고 고정된 8:2 표본으로 분할합니다.")
    for i, (col, group) in enumerate(zip(st.columns(3), ["금전적 보상", "일과 삶의 균형", "성장 및 비금전적 보상"])):
        with col:
            with st.container(border=True, key=f"reward_card_{i}"):
                icons = {
                    "금전적 보상": "💰",
                    "일과 삶의 균형": "⚖️",
                    "성장 및 비금전적 보상": "🌱"
                }
                st.subheader(f"{icons[group]} {group}")
                subset=[c for c in SELECTED if GROUPS[c]==group or
                        (group=="성장 및 비금전적 보상" and GROUPS[c] in ["성장 및 개발","비금전적 보상"])]
                for c in subset: st.write("✓ "+LABELS[c])
                st.caption(f"{len(subset)}개 변수")
    show_df(variable_table())
    st.caption("후보 12개 중 개념적 관련성과 입력 항목의 간결성을 고려해 8개를 사전에 선정했습니다. "
               "평가 데이터 성능을 기준으로 변수를 선택하지 않습니다.")
    x_train,x_test,y_train,y_test=split
    a,b,c=st.columns(3)
    a.metric("학습용 Train",f"{len(x_train):,}명","80%")
    b.metric("평가용 Test",f"{len(x_test):,}명","20%")
    c.metric("원본 독립변수",len(SELECTED))
    counts=pd.DataFrame({"클래스":["만족(Y=0)","불만족(Y=1)"],
                         "Train":[(y_train==0).sum(),(y_train==1).sum()],
                         "Test":[(y_test==0).sum(),(y_test==1).sum()]})
    show_df(counts)
    fig=px.bar(counts.melt(id_vars="클래스",var_name="데이터",value_name="표본 수"),x="데이터",y="표본 수",
               color="클래스",color_discrete_sequence=[SAT,DIS],barmode="stack",text_auto=True)
    figure(fig,"partition_counts",310)
    st.caption("층화 분할(stratify=Y), random_state=42. 두 데이터 모두 만족·불만족 5:5 비율을 유지합니다.")

# PAGE 5. 모형 개발 및 재학습
def training(split):
    page_title("🔧 예측모형 개발","하이퍼파라미터를 변경하고 같은 학습 버튼으로 재학습합니다.")
    models=ensure_models(split)
    st.info("기본 모형이 먼저 준비됩니다. 원하는 모형의 설정을 변경해 학습하면 결과 비교 및 시뮬레이션에 반영됩니다.")
    for tab,name in zip(st.tabs(MODEL_NAMES),MODEL_NAMES):
        with tab:
            desc={"Logistic Regression":"해석이 쉬운 기준 분류모형으로, 선형 결합을 이용하여 클래스 확률을 추정합니다.",
                  "Decision Tree":"질문을 반복하여 데이터의 비선형 분류 규칙을 학습하고 변수 중요도를 제공합니다.",
                  "MLP":"은닉층을 통해 비선형 관계를 학습하는 인공신경망 모형입니다."}[name]
            st.write(desc)
            params=st.session_state["model_params"][name]
            def reset_settings(model_name=name):
                for param,val in DEFAULTS[model_name].items():
                    st.session_state[f"setting_{model_name}_{param}"] = val[0] if param=="hidden_layer_sizes" else val
            st.button("기본 설정값 불러오기", key=f"reset_{name}", on_click=reset_settings,
                      help="입력값만 초기화합니다. 모형 학습 실행 버튼을 누르면 적용됩니다.")
            with st.form(f"form_{name}"):
                a,b=st.columns(2)
                if name=="Logistic Regression":
                    settings={"max_iter":a.number_input("최대 반복 횟수",100,5000,int(params["max_iter"]),100,key=f"setting_{name}_max_iter"),
                              "C":b.number_input("규제 강도의 역수 C",.01,100.,float(params["C"]),.1,key=f"setting_{name}_C")}
                elif name=="Decision Tree":
                    settings={"max_depth":a.slider("최대 트리 깊이",1,12,int(params["max_depth"]),key=f"setting_{name}_max_depth"),
                              "min_samples_leaf":b.slider("최소 말단 노드 표본 수",1,100,int(params["min_samples_leaf"]),key=f"setting_{name}_min_samples_leaf")}
                else:
                    settings={"hidden_layer_sizes":(a.slider("은닉 노드 수 (은닉층 1개)",2,50,int(params["hidden_layer_sizes"][0]),key=f"setting_{name}_hidden_layer_sizes"),),
                              "activation":b.selectbox("활성화 함수",["logistic","relu","tanh"],index=["logistic","relu","tanh"].index(params["activation"]),key=f"setting_{name}_activation"),
                              "max_iter":a.number_input("최대 반복 횟수",100,2000,int(params["max_iter"]),100,key=f"setting_{name}_max_iter"),
                              "learning_rate_init":b.number_input("학습률",.0001,.1,float(params["learning_rate_init"]),.001,format="%.4f",key=f"setting_{name}_learning_rate_init")}
                submitted=st.form_submit_button("▶️ 모형 학습 실행",type="primary",use_container_width=True)
            if submitted:
                try:
                    with st.spinner(f"{name} 학습 중…"):
                        train_one(name,settings,split)
                    st.success("새 설정으로 학습했습니다. PAGE 6·7에 반영됩니다.")
                except Exception as exc:
                    st.error(f"학습 실패: {exc}")
            model=st.session_state["models"][name]
            st.success("학습 완료 · 현재 적용 중인 모형")
            st.json(st.session_state["model_params"][name],expanded=False)
            if name=="Decision Tree":
                with st.expander("🌳 학습된 트리 구조 보기"):
                    # 그래프의 크기를 제한하여 깊은 트리도 확인 가능한 형태로 표시
                    fig,ax=plt.subplots(figsize=(18,7))
                    plot_tree(model.named_steps["model"],feature_names=model.named_steps["preprocess"].get_feature_names_out(),
                              class_names=["Satisfied","Dissatisfied"],filled=True,rounded=True,max_depth=3,fontsize=7,ax=ax)
                    st.pyplot(fig); plt.close(fig)
                    st.caption("가독성을 위해 최대 깊이 3까지 표시합니다. 나머지 분기는 실제 학습에 사용됩니다.")
    st.warning("재학습은 설정 변화에 따른 결과 탐색용입니다. 고정된 Test 성능을 반복적으로 확인하여 "
               "최적 설정을 선택하면 성능이 낙관적으로 평가될 수 있습니다. MLP의 조기 종료에는 학습 표본 내부 검증 데이터만 사용합니다.")

# PAGE 6. 모형 성능 비교
def performance(split):
    page_title("📈 모형 성능 평가 및 비교","불만족(Y=1)을 양성으로 설정하여 세 가지 모형의 성능을 비교합니다.")
    models=ensure_models(split)
    result=evaluate_models(models,split)
    test=result[result.Dataset=="Test"]
    for col,(_,r) in zip(st.columns(3),test.iterrows()):
        col.metric(r["Model"],f"{r['Accuracy']:.2%}",help="평가용 데이터 정확도")
    tabs=st.tabs(["성과지표","혼동행렬","ROC Curve","변수 중요도"])
    with tabs[0]:
        show_df(result.round(4))
        long=test.melt(id_vars=["Model","Dataset"],value_vars=METRICS,var_name="지표",value_name="점수")
        fig=px.bar(long,x="지표",y="점수",color="Model",barmode="group",color_discrete_sequence=MODEL_COLORS)
        fig.update_yaxes(range=[0,1])
        figure(fig,"metrics",410)
        st.caption("Precision·Recall·F1은 불만족(Y=1) 기준입니다. AUC는 두 클래스를 구별하는 능력을 평가합니다.")
        csv_button("⬇️ 모형 성과표 CSV",result,"model_performance.csv","performance_dl")
    with tabs[1]:
        for dataset,x,y in [("Train",split[0],split[2]),("Test",split[1],split[3])]:
            st.subheader(dataset)
            for col,name in zip(st.columns(3),MODEL_NAMES):
                with col:
                    m=confusion_matrix(y,models[name].predict(x),labels=[0,1])
                    fig=go.Figure(go.Heatmap(z=m,x=["만족","불만족"],y=["만족","불만족"],
                                            colorscale=[[0,"#EFF5FF"],[1,UNIVERSE]],text=m,texttemplate="%{text}",showscale=False))
                    fig.update_layout(title=name,xaxis_title="예측",yaxis_title="실제")
                    fig.update_yaxes(autorange="reversed")
                    figure(fig,f"cm_{dataset}_{name}",270)
    with tabs[2]:
        fig=go.Figure()
        for name,color in zip(MODEL_NAMES,MODEL_COLORS):
            prob=probability(models[name],split[1])
            fpr,tpr,_=roc_curve(split[3],prob)
            fig.add_scatter(x=fpr,y=tpr,mode="lines",name=f"{name} (AUC {roc_auc_score(split[3],prob):.3f})",line=dict(color=color,width=2.5))
        fig.add_scatter(x=[0,1],y=[0,1],mode="lines",name="무작위 기준",line=dict(color="#777",dash="dash"))
        fig.update_layout(xaxis_title="False Positive Rate",yaxis_title="True Positive Rate")
        figure(fig,"roc",500)
    with tabs[3]:
        imp=tree_importance(models["Decision Tree"])
        impdf=imp.rename("중요도").reset_index().rename(columns={"index":"변수명"})
        impdf["변수"]=impdf["변수명"].map(LABELS)
        fig=px.bar(impdf.sort_values("중요도"),x="중요도",y="변수",orientation="h",
                   color_discrete_sequence=[PLANET])
        figure(fig,"importance",420)
        show_df(impdf.round(4))
        st.caption("동일한 원본 변수의 더미변수 중요도를 합산했습니다. 중요도는 예측의 기여도이며 인과효과가 아닙니다.")
    with st.expander("📖 모형 성과지표 이해하기"):
        st.markdown("""
        - **Accuracy (정확도)**: 전체 근로자 중 만족·불만족 여부를 올바르게 예측한 비율입니다.
        - **Precision (정밀도)**: 불만족으로 예측한 근로자 중 실제 불만족 근로자의 비율입니다.
        - **Recall (재현율)**: 실제 불만족 근로자 중 불만족으로 올바르게 예측한 비율입니다.
        - **F1-score (F1 점수)**: 정밀도와 재현율의 조화평균으로, 두 지표를 균형 있게 평가합니다.
        - **AUC (ROC 곡선 아래 면적)**: 만족 근로자와 불만족 근로자를 구분하는 능력을 나타내며, 1에 가까울수록 우수합니다.
        """)
        st.info("💡 인적자원관리 관점에서 불만족 근로자를 놓치지 않는 것이 중요하다면 Recall을 중점적으로 살펴볼 수 있습니다.")
    st.warning("균형 평가 표본에서 계산한 성능이므로 실제 근로자 모집단의 성능 및 불만족 확률과 다를 수 있습니다. "
               "2023년 횡단면 자료는 인과관계를 입증하지 못합니다.")

# PAGE 7. 시뮬레이션: 각 조건의 입력값을 같은 학습된 Pipeline에 전달
def scenario_inputs(sample):
    # 기본값은 관찰된 중앙값 및 조사표 응답 코드에 맞춤
    defaults_before={"earning1_r":300.0,"wtime_r":45.0,"income_pos6":0,"income_pos7":1,"income_pos10":0,
                     "wtime_arr1":1,"emp_tra1":0,"emp_comp_ass1":3}
    defaults_after={"earning1_r":320.0,"wtime_r":40.0,"income_pos6":1,"income_pos7":1,"income_pos10":1,
                    "wtime_arr1":3,"emp_tra1":1,"emp_comp_ass1":2}
    before,after={},{}
    previous=st.session_state.get("scenario_inputs",(defaults_before,defaults_after))
    with st.form("scenario"):
        a,b=st.columns(2)
        for col,title,side,stored,key in [(a,"현재 보상조건",before,previous[0],"before"),(b,"개선 보상조건",after,previous[1],"after")]:
            with col:
                st.subheader(title)
                for c in SELECTED:
                    if c in NUM:
                        unit="만원" if c==NUM[0] else "시간/주"
                        # 입력 범위를 관측된 값에 맞추되 기본 시나리오는 항상 포함
                        maximum=float(max(sample[c].max(),stored[c]))
                        side[c]=st.number_input(f"{LABELS[c]} ({unit})",min_value=0.0,max_value=maximum,
                                                value=float(stored[c]),step=1.0,key=f"sim_{key}_{c}")
                    else:
                        options=list(CODES[c])
                        side[c]=st.selectbox(LABELS[c],options,index=options.index(stored[c]),
                                            format_func=CODES[c].get,key=f"sim_{key}_{c}")
        submitted=st.form_submit_button("🧪 시뮬레이션 실행",type="primary",use_container_width=True)
    return before,after,submitted

def scenario_predictions(models,before,after):
    data=pd.DataFrame([before,after],columns=SELECTED)
    rows=[]
    for name in MODEL_NAMES:
        model=models[name]
        p=probability(model,data)*100
        pred=model.predict(data)
        rows.append({"모형":name,"현재 확률(%)":p[0],"개선 확률(%)":p[1],
                     "변화량(%p)":p[1]-p[0],"현재 분류":CODES["Y"][pred[0]],"개선 분류":CODES["Y"][pred[1]]})
    return pd.DataFrame(rows)

def simulation(sample,split):
    page_title("🧪 시뮬레이션","현재와 개선 보상조건을 입력하여 동일한 모형의 불만족 예측 결과를 비교합니다.")
    models=ensure_models(split)
    st.caption("기본 입력값은 가상의 예시입니다. 개인을 식별하는 정보 없이 보상조건만 입력합니다.")
    st.info("조직 차원의 총보상 조건 검토를 위한 교육용 시뮬레이션입니다. 개인의 채용·해고·보상 차등 등 인사 결정에는 사용하지 마세요.")
    before,after,submitted=scenario_inputs(sample)
    if submitted:
        st.session_state["scenario_inputs"]=(before.copy(),after.copy())
        st.session_state["scenario_result"]=(before.copy(),after.copy(),scenario_predictions(models,before,after))
    if "scenario_result" not in st.session_state:
        st.caption("보상조건을 입력한 뒤 시뮬레이션 실행 버튼을 누르세요.")
        return
    before,after,result=st.session_state["scenario_result"]
    section("1. 모형별 예측 결과")
    st.caption("최근 실행 결과입니다. 입력을 바꾼 후 같은 버튼을 다시 실행하면 갱신됩니다.")
    for col,(_,r) in zip(st.columns(3),result.iterrows()):
        with col:
            with st.container(border=True):
                st.subheader(r["모형"])
                st.caption("현재 → 개선 불만족 예측 확률")
                st.metric("개선 조건",f"{r['개선 확률(%)']:.1f}%",f"{r['변화량(%p)']:+.1f}%p",delta_color="off")
                st.write(f"현재 **{r['현재 확률(%)']:.1f}%** · **{r['현재 분류']} → {r['개선 분류']}**")
    section("2. 개선 전후 예측 확률 비교")
    long=result.melt(id_vars="모형",value_vars=["현재 확률(%)","개선 확률(%)"],var_name="조건",value_name="불만족 예측 확률(%)")
    long["조건"]=long["조건"].map({"현재 확률(%)":"현재 보상조건","개선 확률(%)":"개선 보상조건"})
    fig=px.bar(long,x="모형",y="불만족 예측 확률(%)",color="조건",barmode="group",
               color_discrete_map={"현재 보상조건":PLANET,"개선 보상조건":VENUS},text_auto=".1f")
    fig.update_yaxes(range=[0,100])
    figure(fig,"scenario_compare",380)
    section("3. 보상항목별 변경 내용")
    changes=[]
    for c in SELECTED:
        fmt=lambda v: CODES[c].get(v,str(v)) if c in CODES else f"{v:g}"+("만원" if c==NUM[0] else "시간")
        changes.append({"보상항목":LABELS[c],"현재 조건":fmt(before[c]),"개선 조건":fmt(after[c]),
                        "변경":"변경" if before[c]!=after[c] else "유지"})
    changes=pd.DataFrame(changes)
    show_df(changes)
    section("4. 시뮬레이션 결과 해석 및 한계")
    decreases=result[result["변화량(%p)"]< -1e-8]
    increases=result[result["변화량(%p)"]> 1e-8]
    no_change=len(result)-len(decreases)-len(increases)
    st.write(f"불만족 예측 확률이 감소한 모형은 **{len(decreases)}개**, 증가한 모형은 **{len(increases)}개**, "
             f"변화 없는 모형은 **{no_change}개**입니다.")
    improved_class=((result["현재 분류"]=="불만족") & (result["개선 분류"]=="만족")).sum()
    st.write(f"불만족에서 만족으로 분류가 바뀐 모형은 **{improved_class}개**입니다.")
    if len(decreases)==3:
        st.info("세 모형 모두 입력된 개선 조건에서 낮은 불만족 예측값을 보였습니다. "
                "변경한 보상조건 조합을 추가 검토할 수 있습니다.")
    elif len(increases)==3:
        st.info("세 모형 모두 입력된 개선 조건에서 높은 불만족 예측값을 보였습니다. "
                "보상조건 조합을 다시 검토해 보세요.")
    elif no_change==3:
        st.info("세 모형의 예측값이 유지되었습니다. 변경 조건이나 분류 규칙의 영향을 검토하세요.")
    else:
        st.info("모형별 예측 변화가 일치하지 않습니다. 이를 개선 효과로 단정하지 말고 다른 조건과 실제 만족도 조사를 함께 검토하세요.")
    st.warning("5:5 균형 표본에서 학습된 확률이므로 실제 불만족 발생 확률과 동일하지 않습니다. "
               "동일 모형 내 조건별 출력 비교이며, 보상조건 변경의 인과적 효과나 비용 대비 효과를 추정하지 않습니다.")
    # 현재 결과와 입력 조건을 한 파일의 각 모형 행에 저장
    export=result.copy()
    for _,row in changes.iterrows():
        export["현재_"+row["보상항목"]]=row["현재 조건"]
        export["개선_"+row["보상항목"]]=row["개선 조건"]
    csv_button("⬇️ 시뮬레이션 결과 CSV",export.round(4),"simulation_results.csv","scenario_dl")

# 메인 실행: 사이드바, 데이터 로딩, 공통 상태 유지 및 페이지 선택
def main():
    authenticate()
    with st.sidebar:
        st.markdown("""
            <div style="text-align: center; color: #FFFFFF;">
                <div style="font-size: 26px; font-weight: 700;
                            line-height: 1.2; margin-bottom: 12px;">
                    📊 Total Rewards<br>Analytics
                </div>
                <div style="font-size: 13px; font-weight: 400;
                            line-height: 1.5; color: #D0E3FF;">
                    총보상이론 기반<br>근로환경 만족도 예측
                </div>
            </div>
        """, unsafe_allow_html=True)
        st.divider()
        choice=st.radio("페이지 선택",PAGES,label_visibility="collapsed",key="page_nav")
        st.divider()
        st.markdown("**📁 분석 데이터**")
        uploaded = st.file_uploader(
            "근로환경조사 원본 CSV 업로드",
            type="csv",
            key="kwcs_file"
        )

        if uploaded is not None:
            contents = uploaded.getvalue()
            filename = uploaded.name
        else:
            contents = None
            filename = ""
        if st.button("로그아웃", use_container_width=True, key="logout_btn"):
            st.session_state.clear()
            st.rerun()
    if contents is None:
        page_title(
            "Total Rewards Analytics",
            "총보상이론 기반 근로환경 만족도 예측"
        )
        st.info("왼쪽 사이드바에서 2023년 제7차 근로환경조사 원시자료 CSV 파일을 업로드해 주세요.")
        st.stop()
    try:
        with st.spinner("데이터를 준비하는 중입니다…"):
            full,sample,info=prepare_data(contents)
    except (ValueError,UnicodeError,pd.errors.ParserError) as exc:
        st.error(f"데이터를 읽지 못했습니다: {exc}")
        st.stop()
    # 다른 데이터 파일을 선택하면 기존 모형과 시뮬레이션 결과를 폐기
    fingerprint=hashlib.sha256(contents).hexdigest()
    if st.session_state.get("data_id")!=fingerprint:
        for k in list(st.session_state):
            if k.startswith(("sim_","form_","setting_")) or k in ["scenario_inputs","scenario_result","model_params","models"]:
                del st.session_state[k]
        st.session_state["data_id"]=fingerprint
        st.session_state["models"]={}
        st.session_state["model_params"]={}
    with st.sidebar:
        st.success(f"데이터 준비 완료 · {len(sample):,}명")
        st.caption("만족 1,500 · 불만족 1,500")
        st.caption(f"학습된 모형 {len(st.session_state['models'])}/3")
    split=split_data(sample)
    funcs=[lambda:home(full,sample,info,filename),lambda:exploration(full,sample),
           lambda:preprocessing(sample,split),lambda:partition(sample,split),lambda:training(split),
           lambda:performance(split),lambda:simulation(sample,split)]
    funcs[PAGES.index(choice)]()
    st.divider()
    st.caption("제7차 근로환경조사(2023), 산업안전보건연구원 · 총보상이론 기반 근로환경 만족도 예측")

if __name__=="__main__":
    main()
