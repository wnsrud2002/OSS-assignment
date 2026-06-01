"""
OSS 과제: 와인 데이터셋을 활용한 머신러닝 분류
"""
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split


def main():
    # 데이터셋 로드
    wine = load_wine()
    X, y = wine.data, wine.target

    print(f"데이터 shape: {X.shape}")
    print(f"클래스 개수: {len(wine.target_names)}")
    print(f"클래스 이름: {wine.target_names}")

    # Train/Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Train: {X_train.shape}, Test: {X_test.shape}")


if __name__ == "__main__":
    main()