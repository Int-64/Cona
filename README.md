> [!CAUTION]
> Cona는 학습 및 연구 목적으로 제작되었으며, 예측 결과를 포함한 제공되는 모든 데이터는 투자 권유나 금융 자문을 목적으로 하지 않습니다.
>
> 출처 및 데이터 이용 고지는 README.md 파일 하단에 있습니다.

# Cona: 10년물 미국 국채 금리 예측을 위한 머신러닝 모델
코나는 미국 경제와 금융 시장의 핵심 지표들을 분석해, 앞으로 90영업일(4개월) 동안의 미국 국채 10년물 금리 분포를 예측하는 머신러닝 프로젝트입니다.

분위수 회귀 기반으로 중앙값과 90% 예측 구간을 산출해서 시계열 데이터 누수를 통제한 Out-of-Sample 검증을 통해 금리를 예측합니다.

가볍고, 빠르고, 작습니다.

## 폴더 구조
- `data/`: csv 데이터가 저장되어있는 폴더입니다. 머신러닝에 필요한 데이터가 저장되어있습니다.
    - `preprocessed/`: 1차로 전처리된 데이터들이 저장되어있는 폴더입니다.
- `models/`: 최종 선정된 모델들이 저장된 폴더입니다.
- `src/`: 데이터 전처리, 모델 학습, 하이퍼파라미터 튜닝, 최종 검증 노트북 파일이 있는 폴더입니다.
    - `mcp/`: MCP 서버 파일 소스가 들어있는 폴더입니다.
- `output/`: 선형 회귀, 랜덤 포레스트 모델이 test 데이터를 예측한 결과 csv 파일 모음입니다.

## Quick Start
모델이 필요하다면 `models/` 파일의 모델을 사용해주세요. LightGBM 모델 사용을 권장합니다.

소스코드가 필요하다면 다음 명령을 실행해주세요:
```bash
git clone --branch main --single-branch --depth 1 https://github.com/Int-64/Cona.git
```

## 의존성
Cona는 다음 의존성이 필요합니다. pip로 설치해주세요. 설치법은 각 의존성의 공식 문서를 참조해주세요.
```
fastmcp
lightgbm
matplotlib
joblib
numpy
pandas
optuna
sklearn
```

## 출처 및 데이터 이용 고지
> [!IMPORTANT]
> The Effective Federal Funds Rate (EFFR) is subject to the Terms of Use posted at newyorkfed.org. The New York Fed is not responsible for publication of the EFFR by Cona, does not sanction or endorse any particular republication, and has no liability for your use.
> 
> Cona is not affiliated with the New York Fed. The New York Fed does not sanction, endorse, or recommend any products or services offered by Cona.

코나는 금리, 실질 금리, 실효 금리, CPI, PCE, 실업률, 국채 입찰, FSI 데이터를 학습에 사용합니다.

출처는 다음과 같습니다.
- 금리, 실질 금리: 연방준비제도
- EFFR: 뉴욕 연은(newyorkfed.org)
- CPI, 실업률: BLS
- PCE: BEA
- 국채 입찰: https://fiscaldata.treasury.gov/
- FSI: OFR
