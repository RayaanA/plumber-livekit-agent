from google_auth_oauthlib.flow import InstalledAppFlow
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
import os, json

SCOPES = ["https://www.googleapis.com/auth/calendar"]
flow = InstalledAppFlow.from_client_secrets_file("credentials.json", SCOPES)
flow.redirect_uri = "http://localhost"
auth_url, _ = flow.authorization_url(access_type="offline",include_granted_scopes="true",prompt="consent")
print("\nGo to this URL:\n", auth_url)
code = input("\nPaste the code here: ").strip()
flow.fetch_token(code=code)
creds = flow.credentials
with open("token.json", "w") as f:
    f.write(creds.to_json())
print("\n✅ Token saved successfully to token.json")
