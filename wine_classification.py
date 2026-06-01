"""
OSS 과제: 와인 데이터셋을 활용한 머신러닝 분류
"""
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier


def main():
    # 데이터셋 로드
    wine = load_wine()
    X, y = wine.data, wine.target

    # Train/Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Train: {X_train.shape}, Test: {X_test.shape}")

    # 모델 학습
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    print("모델 학습 완료!")


if __name__ == "__main__":
    main()