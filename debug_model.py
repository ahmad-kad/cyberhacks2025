from model_utils import train_medical_model, build_medical_model
import numpy as np

try:
    model = build_medical_model(30, 'insecure')
    X = np.random.randn(10, 30)
    y = np.random.randint(0, 2, 10)
    res = train_medical_model(model, X, y, epochs=1)
    print(f"Result type: {type(res)}")
except Exception as e:
    print(f"Error: {e}")
