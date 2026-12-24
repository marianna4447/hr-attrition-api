# HR Attrition API (вариант 6)
docker build -t hr-attrition-api:1.0.0 .
docker run -d -p 8000:8000 --name hr-api hr-attrition-api:1.0.0
curl http://localhost:8000/health
Swagger: http://localhost:8000/docs
Нагрузочный тест: pip install requests matplotlib numpy, затем python load_test.py
