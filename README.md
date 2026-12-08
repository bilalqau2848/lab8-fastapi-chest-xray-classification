
# Lab 8: FastAPI-Based Chest X-ray Classification API

## 1. Project Overview

This project deploys a fine-tuned ResNet18 deep learning model through a FastAPI application. The model classifies chest X-ray images into two categories:

- Normal
- Pneumonia

The application provides REST API endpoints for health monitoring, image prediction, and combined image and note analysis.

## 2. Model Information

- Model: ResNet18
- Framework: PyTorch
- Input: Chest X-ray image
- Image size: 224 × 224
- Classification classes: Normal and Pneumonia
- Device: CPU

## 3. API Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/health` | GET | Checks API and model availability |
| `/predict` | POST | Predicts the class of an X-ray image |
| `/analyze` | POST | Performs image analysis and masks selected personal information |

Interactive API documentation is available through `/docs`.

## 4. Error Handling

The API handles the following cases:

- HTTP 415: Unsupported file type
- HTTP 413: Image exceeds the 5 MB limit
- HTTP 400: Corrupted or invalid image
- HTTP 422: Missing required image file

## 5. Automated Testing

The project includes eight automated tests in `test_api.py`.

### Test Results

```text
8 passed in 5.78s


## 9. Performance Benchmark

The API was tested using 50 sequential prediction requests on a CPU.

| Metric | Result |
|---|---:|
| Successful Requests | 50 |
| Average Latency | 67.09 ms |
| P50 Latency | 66.49 ms |
| P95 Latency | 70.95 ms |
| Maximum Latency | 81.21 ms |
| Device | CPU |

The benchmark measures sequential request latency, not simultaneous-user throughput.

## 10. Conclusion

The project successfully deploys a ResNet18 chest X-ray classification model through FastAPI. All eight automated tests passed, and the API completed 50 sequential benchmark requests successfully.
