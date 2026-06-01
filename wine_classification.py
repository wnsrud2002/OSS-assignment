"""
OSS 과제: 와인 데이터셋을 활용한 머신러닝 분류
"""
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report


def main():
    # 데이터셋 로드
    wine = load_wine()
    X, y = wine.data, wine.target

    # Train/Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 모델 학습
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    # 예측 및 평가
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    print(f"Test Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    print("\n[Classification Report]")
    print(classification_report(y_test, y_pred, target_names=wine.target_names))


if __name__ == "__main__":
    main()