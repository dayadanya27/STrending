
import requests

url = "https://generativelanguage.googleapis.com"

try:
    response = requests.get(url, timeout=20)
    print("Соединение установлено!")
    print("HTTP status:", response.status_code)

except requests.exceptions.SSLError as e:
    print("SSL ERROR:", repr(e))

except requests.exceptions.RequestException as e:
    print("CONNECTION ERROR:", repr(e))
