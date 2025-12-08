import os
from src.inference.predict import load_final_model, predict_single_image

def test_predict_single_image_child():
    model = load_final_model()
    img_path = os.path.join("tests", "child.jpg")
    assert os.path.exists(img_path)

    result = predict_single_image(img_path, model)
    assert "age" in result
    assert "gender" in result
    assert "gender_probability" in result
    assert isinstance(result["age"], int)
