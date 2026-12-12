import json, urllib.request, urllib.error
from .engine import Processor

class DNNClient:
    def __init__(self, api_key, server_url="http://localhost:8080"):
        self.api_key = api_key
        self.server_url = server_url.rstrip('/')
        self._validate_key()

    def _validate_key(self):
        try:
            req = urllib.request.Request(
                f"{self.server_url}/validate",
                headers={"Authorization": f"Bearer {self.api_key}"}
            )
            with urllib.request.urlopen(req) as response:
                data = json.loads(response.read().decode())
                if not data.get("valid"):
                    raise PermissionError("Invalid API key")
                self.user_id = data.get("user_id")
                self.quota_remaining = data.get("quota_remaining")
        except urllib.error.HTTPError as e:
            if e.code == 401:
                raise PermissionError("Invalid API key")
            raise

    def create_brain(self, input_size, output_size):
        return Processor(input_size, output_size)

    def save_brain(self, brain):
        data = brain.to_dict()
        req = urllib.request.Request(
            f"{self.server_url}/brain",
            data=json.dumps({"brain": data}).encode(),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json"
            },
            method="POST"
        )
        with urllib.request.urlopen(req) as response:
            return json.loads(response.read().decode())

    def load_brain(self, brain_id):
        req = urllib.request.Request(
            f"{self.server_url}/brain/{brain_id}",
            headers={"Authorization": f"Bearer {self.api_key}"}
        )
        with urllib.request.urlopen(req) as response:
            data = json.loads(response.read().decode())
            return Processor.from_dict(data["brain"])

    def usage(self):
        req = urllib.request.Request(
            f"{self.server_url}/usage",
            headers={"Authorization": f"Bearer {self.api_key}"}
        )
        with urllib.request.urlopen(req) as response:
            return json.loads(response.read().decode())
