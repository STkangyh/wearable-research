# EESM19 IMU-only sleep staging baseline (sub-019, sub-020)

손목 actigraphy(GENEActiv, 100 Hz)만으로 30초 epoch sleep stage를 예측하는 baseline.
평가는 leave-one-subject-out(sub-019 ↔ sub-020)이고, 정답은 scorer1 label이다(code 7 제외).
Label 코드는 추정값이다: 1=W, 2=REM, 3=N1, 4=N2, 5=N3, 7=artifact (논문으로 확인 필요).

## 실행 순서
이 폴더(code/eesm19_analysis/sleep_baseline)에서 실행한다. 데이터는 기본으로 프로젝트 루트의 data/eesm19를 읽고, 다른 위치라면 환경 변수 EESM19_ROOT로 지정한다.
1. `python load.py`: actigraphy와 scoring을 cache/*.npz로 변환
2. `python features.py`: 시간 정렬 보정 후 epoch feature를 epoch_features.pkl로 저장
3. `python train_tabular.py`: threshold, logistic regression, LightGBM 학습
4. `python train_seq.py`: BiGRU 학습 (CPU 약 30분, 3 seeds × 4 tasks)
5. `python make_figure.py`: 결과 그림 생성

필요 패키지: numpy, pandas, scipy, scikit-learn, lightgbm, torch, matplotlib

## 시간 정렬 보정
sessions.tsv의 시작 시각과 diary의 'Start of recording' 손글씨 시각을 비교해 정수 시간 오차만 보정한다(label은 쓰지 않음).
- sub-019 ses-002: sessions.tsv 00:49, diary 23:49 → +1 h
- sub-020 ses-004: sessions.tsv 23:40, diary 22:40 → +1 h
- 나머지 6박은 보정 없음. 다만 몇 분 단위 오차는 남아 있다. 정밀하게 맞추려면 .set 파일의 EEG.etc.acc와 sync 흔들기 구간을 맞춰야 한다.

## Feature
epoch별 |acc| 통계, 축별 std, jerk, arm angle 변화(van Hees), 주파수 대역 비율, light, temp를 쓴다.
여기에 night 단위 정규화, 2.5–20분 rolling mean/max, 직전·직후 움직임까지의 거리를 더한다.
rel_pos(밤 안에서의 상대 위치)는 밤 전체 길이가 필요해서 offline에서만 쓸 수 있다.
