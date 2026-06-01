"""
OSS 과제: 와인 데이터셋을 활용한 머신러닝 분류 모델
Dataset: sklearn load_wine
Model: RandomForestClassifier
"""

from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import numpy as np


def main():
    # 1. 데이터셋 로드
    print("=" * 60)
    print("1. 데이터셋 로드")
    print("=" * 60)
    wine = load_wine()
    X, y = wine.data, wine.target

    print(f"전체 데이터 shape: {X.shape}")
    print(f"feature 개수: {X.shape[1]}")
    print(f"클래스 개수: {len(wine.target_names)}")
    print(f"클래스 이름: {wine.target_names}")

    # 2. Train/Test Split
    print("\n" + "=" * 60)
    print("2. Train/Test Split (8:2)")
    print("=" * 60)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Train 크기: {X_train.shape}")
    print(f"Test 크기:  {X_test.shape}")

    # 3. 머신러닝 모델 학습 (하이퍼파라미터 튜닝: max_depth 추가)
    print("\n" + "=" * 60)
    print("3. 모델 학습 (RandomForestClassifier)")
    print("=" * 60)
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=5,
        random_state=42
    )
    model.fit(X_train, y_train)
    print("학습 완료!")
    print(f"하이퍼파라미터: n_estimators=100, max_depth=5")

    # 4. 예측 및 정확도 출력
    print("\n" + "=" * 60)
    print("4. 예측 및 평가")
    print("=" * 60)
    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    print(f"\nTest Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")

    print("\n[Classification Report]")
    print(classification_report(y_test, y_pred, target_names=wine.target_names))

    print("[Confusion Matrix]")
    print(confusion_matrix(y_test, y_pred))

    # 5. Feature Importance
    print("\n" + "=" * 60)
    print("5. Feature Importance (상위 5개)")
    print("=" * 60)
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1][:5]
    for i, idx in enumerate(indices, 1):
        print(f"{i}. {wine.feature_names[idx]:30s} : {importances[idx]:.4f}")


if __name__ == "__main__":
    main()