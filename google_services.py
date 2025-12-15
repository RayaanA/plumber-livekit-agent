# ai_receptionist.py
import os
import json
from datetime import datetime, timedelta, time as dt_time
from typing import Optional, List, Dict, Tuple
from zoneinfo import ZoneInfo
from dotenv import load_dotenv

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from google.oauth2 import service_account
from googleapiclient.discovery import build
import requests
# OpenAI (user already used this import style)
from openai import OpenAI
import aiohttp
import asyncio
import logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
load_dotenv(dotenv_path=".env.local")
# --- Constants ---
SCOPES = [
    "https://www.googleapis.com/auth/calendar",
    "https://www.googleapis.com/auth/spreadsheets",
]
CALENDAR_ID = os.getenv("CALENDAR_ID_SERVICES")
SPREADSHEET_ID = os.getenv("SHEET_ID_SERVICES")
SHEET_NAME = "appointments"
TIMEZONE = ZoneInfo("America/New_York")

# Business hours mapping: weekday() where Monday=0 ... Sunday=6
BUSINESS_HOURS = {
    0: (dt_time(9, 0), dt_time(17, 0)),   # Monday
    1: (dt_time(9, 0), dt_time(17, 0)),   # Tuesday
    2: (dt_time(9, 0), dt_time(17, 0)),   # Wednesday
    3: (dt_time(9, 0), dt_time(17, 0)),   # Thursday
    4: (dt_time(9, 0), dt_time(17, 0)),   # Friday
    5: (dt_time(9, 0), dt_time(13, 30)),  # Saturday
    6: None,                              # Sunday closed
}

SLOT_DURATION_MIN = 30  # minutes
LOOKAHEAD_DAYS_DEFAULT = 7
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

llm_client = OpenAI(api_key=OPENAI_API_KEY)  # expects OPENAI_API_KEY env var

TME_INTERPRETATION_PROMPT = """You are a scheduling time interpreter. 
    Input is a natural-language string. Output EXACT JSON only with the following structure:

    {{
    "ai_reply": {{
        "start_time": "<ISO8601 with timezone>",
        "end_time": "<ISO8601 with timezone>",
        "block": <true|false>,
        "error": "<optional string>"
    }}
    }}

    Rules:
    - Timezone must be America/New_York (e.g. 2025-10-15T09:30:00-04:00).
    - Always return times in the future relative to NOW.
    - Respect business hours:
    - Mon–Fri: 09:00–17:00
    - Sat: 09:00–13:30
    - Sun: Closed
    - If the input requests a specific time within business hours -> set start_time to that time and end_time to +2 hour, block=false.
    - If the input is a day-only or ambiguous -> return a range that covers an appropriate day/time and set block=true.
    - If Sunday is requested -> return error "Closed on Sundays".
    - NEVER return times before NOW.
    - The "block" flag tells the system if you reserved a range (true) or gave a precise slot suggestion (false).

    NOW: {now}
    IMPORTANT: Carefully calculate the date for the requested day. If it's a day of the week (like "Saturday"), find the next future occurrence of that day starting from NOW.
    """
"""
def _now_iso() -> str:
    now = datetime.now(TIMEZONE)
    day_name = now.strftime('%A')  # e.g., "Sunday"
    return f"{day_name}, {now.isoformat()}"
"""
TIME_INTERPRETATION_PROMPT = """You are a time interpreter for a scheduling system.
Convert natural language into structured appointment times.

CURRENT TIME: {now}

OUTPUT (JSON only):
{{
  "ai_reply": {{
    "start_time": "<ISO8601 with -05:00 timezone>",
    "end_time": "<ISO8601 with -05:00 timezone>",
    "block": <true|false>,
    "error": "<string or null>"
  }}
}}

BUSINESS HOURS:
Mon-Fri: 09:00-17:00 | Sat: 09:00-13:30 | Sun: Closed

CORE RULES:
1. Calculate dates by counting forward from CURRENT TIME - never backward
2. When user says a day of week (Monday-Saturday), find the NEXT occurrence of that day
3. When user says "next week [day]", add 7+ days to reach that day in the following week
4. When user says "tomorrow", add exactly 1 day
5. When user says a specific time, use it; otherwise use start of business hours (09:00)
6. All times MUST be in the future (after CURRENT TIME)

BLOCK FLAG:
- block=false: User specified exact time (e.g., "Friday at 2pm") → start_time = specified, end_time = +2 hours
- block=true: User gave vague time (e.g., "Friday", "next week") → start_time = 09:00, end_time = end of business hours

ERRORS:
- Sunday requested → "We're closed on Sundays"
- Past time → "That time has already passed"
- Outside business hours → "That's outside our business hours"

EXAMPLES:

Input: "Friday" | CURRENT TIME: Monday Oct 27, 2025 16:00
Think: Next Friday from Oct 27 = Oct 31 (4 days forward)
Output: {{"start_time": "2025-10-31T09:00:00-04:00", "end_time": "2025-10-31T17:00:00-04:00", "block": true, "error": null}}

Input: "Saturday at 2pm" | CURRENT TIME: Monday Oct 27, 2025 16:00
Think: Next Saturday from Oct 27 = Nov 2 (6 days forward), specific time given
Output: {{"start_time": "2025-11-02T14:00:00-04:00", "end_time": "2025-11-02T16:00:00-04:00", "block": false, "error": null}}

Input: "next week Tuesday" | CURRENT TIME: Monday Oct 27, 2025 16:00
Think: Next week = add 7 days minimum, then find Tuesday = Nov 4
Output: {{"start_time": "2025-11-04T09:00:00-04:00", "end_time": "2025-11-04T17:00:00-04:00", "block": true, "error": null}}

Input: "tomorrow at 10am" | CURRENT TIME: Monday Oct 27, 2025 16:00
Think: Oct 27 + 1 day = Oct 28, specific time given
Output: {{"start_time": "2025-10-28T10:00:00-04:00", "end_time": "2025-10-28T12:00:00-04:00", "block": false, "error": null}}

Input: "this weekend" | CURRENT TIME: Monday Oct 27, 2025 16:00
Think: Next Saturday = Nov 2
Output: {{"start_time": "2025-11-02T09:00:00-04:00", "end_time": "2025-11-02T13:30:00-04:00", "block": true, "error": null}}

Input: "Sunday" | CURRENT TIME: any
Output: {{"start_time": null, "end_time": null, "block": false, "error": "We're closed on Sundays"}}

VALIDATION CHECKLIST:
✓ Is start_time AFTER the timestamp in CURRENT TIME?
✓ Is the date calculation correct? (count forward, not backward)
✓ Is the time within business hours?
✓ Does the timezone show -04:00 (or -05:00 if winter)?

Return ONLY valid JSON. No explanations, no extra text.
"""

def _now_iso() -> str:
    """Clear timestamp format for the LLM"""
    now = datetime.now(TIMEZONE).replace(microsecond=0)
    return f"{now.strftime('%A %b %d, %Y %H:%M (%Y-%m-%dT%H:%M:%S%z)')}"
def clean_input_text(s: str) -> str:
    if s is None:
        return ""
    return (
        s.replace("\\", "\\\\")
         .replace('"', '\\"')
         .replace("\n", "\\n")
         .replace("\r", "\\r")
         .replace("\t", "\\t")
    )
SCOPES = ["https://www.googleapis.com/auth/calendar"]
CREDENTIALS_FILE = "credentials.json"
TOKEN_FILE = "token.json"

class GoogleCalendarService:
    def __init__(self):
        self.MAPBOX_TOKEN = os.getenv("MAPBOX_ACCESS_TOKEN")
        try:
            self.creds = self._get_credentials()
            #self.creds = self._load_service_account()

            #self.service = build("calendar", "v3", credentials=self.creds)
            # --- Validate calendar access right away ---
            try:
                service = build("calendar", "v3", credentials=self.creds, cache_discovery=False)
                test = service.calendarList().list(maxResults=1).execute()
                cal_count = len(test.get("items", []))
                logging.info(f"[INIT] ✅ Google Calendar API connected ({cal_count} calendars visible).")
            except Exception as e:
                logging.error(f"[INIT] ❌ Failed to access Google Calendar API: {e}")
                if "403" in str(e) or "notAuthorized" in str(e):
                    logging.error(
                        "[HINT] Your service account likely lacks access to the target calendar.\n"
                        "→ Go to https://calendar.google.com/\n"
                        f"→ Share the calendar {CALENDAR_ID}\n"
                        f"→ Add {self.creds.service_account_email} with 'Make changes and manage sharing'."
                    )
                elif "Could not automatically determine credentials" in str(e):
                    logging.error("[HINT] Check that credentials.json is valid and readable.")
                elif "ENOTFOUND" in str(e) or "Connection" in str(e):
                    logging.error("[HINT] Network/DNS error connecting to Google APIs.")
                raise RuntimeError("Google Calendar validation failed. See logs above.")
        except Exception as e:
            logging.exception("[AUTH] Fatal error during Google OAuth initialization.")
            self.creds = None
        if not self.MAPBOX_TOKEN:  
            raise ValueError("MAPBOX_TOKEN environment variable is required")

    @staticmethod
    def _load_service_account():
        """Authenticate using Google Service Account credentials"""
        try:
            creds = service_account.Credentials.from_service_account_file(
                CREDENTIALS_FILE, scopes=SCOPES
            )
            #creds = creds.with_subject("rayaanazmi2@gmail.com")
            logging.info("[AUTH] Loaded service account credentials successfully.")
            return creds
        except Exception as e:
            logging.error(f"[AUTH] Failed to load service account: {e}")
            raise

    @staticmethod
    def _get_credentials():
        creds = None

        # Load existing credentials if available
        if os.path.exists(TOKEN_FILE):
            try:
                creds = Credentials.from_authorized_user_file(TOKEN_FILE, SCOPES)
            except Exception as e:
                logging.warning(f"[AUTH] Failed to load {TOKEN_FILE}: {e}. Forcing reauthentication.")
                creds = None

        # If no valid creds, refresh or reauthenticate
        if not creds or not creds.valid:
            if creds and creds.expired and creds.refresh_token:
                try:
                    logging.info("[AUTH] Refreshing expired credentials...")
                    creds.refresh(Request())
                except Exception as e:
                    logging.warning(f"[AUTH] Refresh failed: {e}. Attempting full reauthentication.")
                    creds = None
            if not creds or not creds.valid:
                logging.info("[AUTH] Initiating new OAuth flow (headless-safe)...")

                # Create new credentials (headless mode)
                flow = InstalledAppFlow.from_client_secrets_file(CREDENTIALS_FILE, SCOPES)
                flow.redirect_uri = "http://localhost"

                # Generate authorization URL manually
                auth_url, _ = flow.authorization_url(
                    access_type="offline",
                    include_granted_scopes="true",
                    prompt="consent"
                )
                print(f"\n[AUTH] Go to this URL in your local browser:\n{auth_url}\n")
                code = input("[AUTH] Paste the authorization code here: ").strip()
                flow.fetch_token(code=code)
                creds = flow.credentials


            # Persist credentials for future use
            try:
                with open(TOKEN_FILE, "w") as token:
                    token.write(creds.to_json())
                    logging.info(f"[AUTH] Saved refreshed credentials to {TOKEN_FILE}")
            except Exception as e:
                logging.error(f"[AUTH] Failed to save credentials: {e}")

        return creds
    
    async def verify_address_with_mapbox(self, address: str):  
        """Uses Mapbox Geocoding API to verify and normalize an address."""  
        try:  
            url = "https://api.mapbox.com/search/geocode/v6/forward"  
            params = {  
                "q": address,  
                "access_token": self.MAPBOX_TOKEN,  
                "limit": 1,  
                "proximity": "-74.6264,40.5930",  
            }  
            
            async with aiohttp.ClientSession() as session:  
                async with session.get(url, params=params, timeout=aiohttp.ClientTimeout(total=5)) as resp:  
                    resp.raise_for_status()  
                    data = await resp.json()  
    
            if not data.get("features"):  
                return {"status": "error", "message": "Address not found or invalid."}  
            
            feature = data["features"][0]  
            coordinates = feature["geometry"]["coordinates"]  
            full_address = feature.get("properties", {}).get("full_address", "Error retrieving address")  
            name = feature.get("properties", {}).get("name", "Error retrieving address")  
            
            return {  
                "status": "success",  
                "normalized_address": full_address,  
                "short_name": name,  
                "latitude": coordinates[1],  
                "longitude": coordinates[0],  
            }  
        except aiohttp.ClientResponseError as e:  
            # HTTP error (404, 500, etc.)  
            return {"status": "error", "message": f"Mapbox API returned error {e.status}: {e.message}"}  
        
        except aiohttp.ClientError as e:  
            # Connection errors, DNS failures, etc.  
            return {"status": "error", "message": f"Network error connecting to Mapbox: {str(e)}"}  
        
        except asyncio.TimeoutError:  
            # Request timeout  
            return {"status": "error", "message": "Mapbox API request timed out. Please try again."}  
        
        except KeyError as e:  
            # Missing expected fields in response  
            return {"status": "error", "message": f"Unexpected Mapbox API response format: missing {str(e)}"}  
        except Exception as e:  
            return {"status": "error", "message": f"Mapbox API failed: {str(e)}"}

    def interpret_time(self, user_input: str) -> Dict:
        """
        Send the natural language time to OpenAI and expect the standardized JSON back.
        Returns parsed JSON dict with keys: ai_reply.start_time, ai_reply.end_time, ai_reply.block, ai_reply.error(optional)
        """
        prompt = TIME_INTERPRETATION_PROMPT.format(now=_now_iso())
        #print("Prompt sent to LLM:\n", prompt)
        # Build messages
        messages = [
            {"role": "system", "content": prompt},
            {"role": "user", "content": user_input},
        ]

        # Try modern Responses API (may vary by SDK version). Fallback to chat completions.
        try:
            resp = llm_client.responses.create(
                model="gpt-4o-mini",
                input=messages,
                # ask for JSON; we will parse whatever text comes back
                max_output_tokens=500,
            )
            # Response shape: resp.output[0].content[0].text OR resp.output_text
            raw_text = None
            if hasattr(resp, "output_text") and resp.output_text:
                raw_text = resp.output_text
            else:
                # try to extract from structure
                try:
                    raw_text = "".join([c.get("text", "") for o in resp.output for c in (o.get("content", []) if isinstance(o, dict) else [])])
                except Exception:
                    raw_text = str(resp)
        except Exception:
            # fallback for older SDKs
            try:
                resp = llm_client.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=messages,
                    max_tokens=500,
                )
                raw_text = resp.choices[0].message["content"]
            except Exception as e:
                return {"ai_reply": {"error": f"OpenAI request failed: {str(e)}"}}

        # Now find JSON in raw_text
        parsed = None
        if not raw_text:
            # As ultimate fallback, attempt to treat user_input as ISO
            return {"ai_reply": {"error": "Empty response from LLM"}}

        # Attempt to locate a JSON substring
        try:
            # Sometimes model returns code block. Find first '{' and last '}'.
            start_idx = raw_text.find("{")
            end_idx = raw_text.rfind("}")
            if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
                json_text = raw_text[start_idx:end_idx + 1]
                parsed = json.loads(json_text)
            else:
                # If no JSON, try to parse entire text as json
                parsed = json.loads(raw_text)
        except Exception:
            # last-ditch: return raw_text in error
            return {"ai_reply": {"error": "Could not parse JSON from LLM output", "raw": raw_text}}

        # Basic validation and normalization
        ai = parsed.get("ai_reply") if isinstance(parsed, dict) else None
        if not ai:
            return {"ai_reply": {"error": "LLM returned invalid structure", "raw": raw_text}}

        # Ensure timezone-aware ISO strings present
        if "start_time" not in ai or "end_time" not in ai:
            return {"ai_reply": {"error": "LLM did not return start_time and end_time", "raw": raw_text}}

        return {"ai_reply": ai}

    def get_available_slots(self, natural_time_input: str, lookahead_days: int = LOOKAHEAD_DAYS_DEFAULT) -> dict:  
        ai_out = self.interpret_time(natural_time_input)  
        ai_reply = ai_out.get("ai_reply", {})
        print(ai_reply)  
        
        if ai_reply.get("error"):  
            return {  
                "type": "error",  
                "message": f"Sorry, I couldn't understand the time requested. {ai_reply['error']}"  
            }  
        
        try:
            requested_start = datetime.fromisoformat(ai_reply["start_time"])
            requested_end = datetime.fromisoformat(ai_reply["end_time"])
            if requested_start.tzinfo is None:
                requested_start = requested_start.replace(tzinfo=TIMEZONE)
            if requested_end.tzinfo is None:
                requested_end = requested_end.replace(tzinfo=TIMEZONE)
        except Exception as e:
            return {  # ✅ Return dict instead of string  
                "type": "error",  
                "message": f"Sorry, I couldn't interpret the timing: {e}"  
            }  

        now = datetime.now(TIMEZONE)
        if requested_end <= now:
            return {  # ✅ Return dict instead of string  
                "type": "error",  
                "message": "That time is already in the past. Please choose a future time."  
            }  
        
        # Specific time request → check direct availability  
        if not ai_reply.get("block", True):  
            if self._is_slot_available(requested_start, requested_end):  
                human_time = requested_start.strftime("%A at %I:%M %p").lstrip("0")  
                return {  
                    "type": "single_slot",  
                    "time_iso": requested_start.isoformat(),  
                    "message": f"We have availability on {human_time}.",  
                    "human_time": human_time  
                }  
            else:  
                alternatives = self._find_free_slots(requested_start, requested_start + timedelta(days=lookahead_days))  
                if not alternatives:
                    return {  # ✅ Return dict instead of string  
                        "type": "fully_booked",  
                        "message": "We don't have availability on that specific time, and we're fully booked for the next few days."  
                    }  
                alt_text = "\n".join(alternatives[:3])
                req_day = requested_start.strftime("%A")
                return {  
                    "type": "alternatives",  
                    "message": f"We don't have availability on that specific time, but here are some alternatives near {req_day}:\n{alt_text}",  
                    "slots": alternatives[:3]  
                }  
        
        # Multiple openings  
        openings = self._find_free_slots(requested_start, requested_start + timedelta(days=lookahead_days))  
        if not openings:  
            return {  
                "type": "fully_booked",  
                "message": "Unfortunately, we're fully booked for the upcoming days."  
            }  
        print(openings)

        return {  
            "type": "multiple_slots",  
            "message": f"Here are some openings: {', '.join(openings[:3])}",  
            "slots": openings[:3]  
        }

    def _is_slot_available(self, start_dt: datetime, end_dt: datetime) -> bool:
        try:
            service = build("calendar", "v3", credentials=self.creds)
            events_result = service.events().list(
                calendarId=CALENDAR_ID,
                timeMin=start_dt.isoformat(),
                timeMax=end_dt.isoformat(),
                singleEvents=True,
                orderBy="startTime",
            ).execute()
            return len(events_result.get("items", [])) == 0
        except Exception as e:
            return {
                "type": "error",  
                "message": f"Invalid credentials"  
            }  


    def _find_free_slots(self, check_start: datetime, check_end: datetime) -> dict:
        """
        Returns specific 2-hour availability slots (e.g., 9–11, 11–1, 1–3)
        and formats them in a natural sentence like:
        "Here are some openings: Wednesday the 22 from 10 AM to 11 AM, Wednesday the 22 from 1 PM to 3 PM"
        """
        try:
            service = build("calendar", "v3", credentials=self.creds)
            events_result = service.events().list(
                calendarId=CALENDAR_ID,
                timeMin=check_start.replace(hour=0, minute=0, second=0, microsecond=0).isoformat(),
                timeMax=check_end.isoformat(),
                singleEvents=True,
                orderBy="startTime",
            ).execute()
            events = events_result.get("items", [])
        except Exception as e:
            return {
                "type": "error",  
                "message": f"Invalid credentials"  
            }  
        busy_periods = []
        for ev in events:
            st = ev.get("start", {}).get("dateTime")
            en = ev.get("end", {}).get("dateTime")
            if st and en:
                busy_periods.append((datetime.fromisoformat(st), datetime.fromisoformat(en)))

        free_slots = []
        cur = check_start.replace(hour=9, minute=0, second=0, microsecond=0)

        while cur < check_end:
            hours = BUSINESS_HOURS.get(cur.weekday())
            if not hours:
                cur += timedelta(days=1)
                cur = cur.replace(hour=9)
                continue

            open_t, close_t = hours
            day_open = datetime.combine(cur.date(), open_t, tzinfo=TIMEZONE)
            day_close = datetime.combine(cur.date(), close_t, tzinfo=TIMEZONE)

            slot_start = day_open
            while slot_start + timedelta(hours=2) <= day_close:
                slot_end = slot_start + timedelta(hours=2)
                overlap = any(s < slot_end and e > slot_start for s, e in busy_periods)
                if not overlap:
                    date_label = slot_start.strftime("%A the %d")
                    start_fmt = slot_start.strftime("%I").lstrip("0")
                    end_fmt = slot_end.strftime("%I %p").lstrip("0")
                    free_slots.append(f"{date_label} from {start_fmt} to {end_fmt}")
                slot_start += timedelta(hours=2)
            cur += timedelta(days=1)
        return free_slots

    def _find_free_blocks(self, check_start: datetime, check_end: datetime) -> List[str]:
        """
        Returns broad availability blocks per day (e.g.,
        'Wednesday 9 AM – 3 PM' or split blocks like 'Thursday 9–12 and 2–5').
        """
        try:
            service = build("calendar", "v3", credentials=self.creds)
            events_result = service.events().list(
                calendarId=CALENDAR_ID,
                timeMin=check_start.replace(hour=0, minute=0, second=0, microsecond=0).isoformat(),
                timeMax=check_end.isoformat(),
                singleEvents=True,
                orderBy="startTime",
            ).execute()
            events = events_result.get("items", [])
        except Exception as e:
            return {
                "type": "error",  
                "message": f"Invalid credentials"  
            }  

        busy_periods = []
        for ev in events:
            st = ev.get("start", {}).get("dateTime")
            en = ev.get("end", {}).get("dateTime")
            if st and en:
                busy_periods.append((datetime.fromisoformat(st), datetime.fromisoformat(en)))

        free_blocks = []
        day = check_start
        while day < check_end:
            hours = BUSINESS_HOURS.get(day.weekday())
            if not hours:
                day += timedelta(days=1)
                continue

            open_t, close_t = hours
            day_open = datetime.combine(day.date(), open_t, tzinfo=TIMEZONE)
            day_close = datetime.combine(day.date(), close_t, tzinfo=TIMEZONE)

            # gather busy intervals for the day
            day_busy = [(s, e) for s, e in busy_periods if s.date() == day.date()]
            day_busy.sort(key=lambda x: x[0])

            # find free ranges within business hours
            cur = day_open
            blocks = []
            for s, e in day_busy:
                if s > cur:
                    blocks.append((cur, s))
                cur = max(cur, e)
            if cur < day_close:
                blocks.append((cur, day_close))

            # format blocks like “9–3” or “9–12 and 2–5”
            if blocks:
                block_texts = []
                for bstart, bend in blocks:
                    st = bstart.strftime("%I").lstrip("0")
                    en = bend.strftime("%I %p").lstrip("0")
                    block_texts.append(f"{st}–{en}")
                date_fmt = day.strftime("%A the %d")
                free_blocks.append(f"{date_fmt} from {st} to {en}")

            day += timedelta(days=1)

        return free_blocks

    def _within_business_hours(self, dt: datetime) -> bool:
        hours = BUSINESS_HOURS.get(dt.weekday())
        if not hours:
            return False
        start_t, end_t = hours
        t = dt.timetz().replace(tzinfo=None)
        return start_t <= t <= end_t

    def book_appointment(self, name: str, start_time_iso: str, phone_number: str, address: str, issue: str, notes: str):
        try:
            start_dt = datetime.fromisoformat(start_time_iso)
            if start_dt.tzinfo is None:
                start_dt = start_dt.replace(tzinfo=TIMEZONE)
            end_dt = start_dt + timedelta(hours=2)

            notes_clean = clean_input_text(notes)
            """
            geo_result = self.verify_address_with_mapbox(address)
            if geo_result["status"] != "success":
                return f"Address validation failed: {geo_result['message']}"
            #print(geo_result)
            address_clean = geo_result["normalized_address"]"""
            calendar_service = build("calendar", "v3", credentials=self.creds)
            event_body = {
                "summary": issue or "Service Appointment",
                "location": address,
                "description": f"Appt for {name}\nNotes: {notes_clean}\nContact: {phone_number}",
                "start": {"dateTime": start_dt.isoformat(), "timeZone": "America/New_York"},
                "end": {"dateTime": end_dt.isoformat(), "timeZone": "America/New_York"},
            }
            created_event = calendar_service.events().insert(calendarId=CALENDAR_ID, body=event_body).execute()
            event_id = created_event.get("id")
            return f"Appointment confirmed for {start_dt.strftime('%A at %I:%M %p')}."
        except Exception as e:
            return {
                "type": "error",  
                "message": f"Could not book appointment. Error: {e}"  
            }  

    def find_appointment(self, phone_number: str):
        """Searches upcoming events for a matching phone number and returns the latest one."""
        try:
            service = build("calendar", "v3", credentials=self.creds)
            now = datetime.now(TIMEZONE)
            future = now + timedelta(days=90)  # look ahead 3 months
            events_result = service.events().list(
                calendarId=CALENDAR_ID,
                timeMin=now.isoformat(),
                timeMax=future.isoformat(),
                singleEvents=True,
                orderBy="startTime",
            ).execute()
            events = events_result.get("items", [])
            matches = []
            for ev in events:
                desc = ev.get("description", "")
                if phone_number in desc:
                    matches.append(ev)
            if not matches:
                return {"status": "error", "message": "No appointments found for this phone number."}

            # pick the most recent (upcoming soonest)
            latest = sorted(matches, key=lambda e: e["start"]["dateTime"])[0]
            event_id = latest["id"]
            summary = latest.get("summary", "")
            start_time = latest.get("start", {}).get("dateTime", "")
            return {
                "status": "success",
                "event_id": event_id,
                "summary": summary,
                "start_time": start_time,
                "event": latest,
            }
        except Exception as e:
            return {"status": "error", "message": f"Search failed: {str(e)}"}

    def cancel_appointment(self, phone_number: str):
        """Automatically finds the latest event for this phone number and cancels it."""
        try:
            found = self.find_appointment(phone_number)
            if found.get("status") != "success":
                return found
            event_id = found["event_id"]
            service = build("calendar", "v3", credentials=self.creds)
            service.events().delete(calendarId=CALENDAR_ID, eventId=event_id, sendUpdates="all").execute()
            return {"status": "success", "message": f"Appointment for {phone_number} canceled.", "event_id": event_id}
        except Exception as e:
            return {"status": "error", "message": f"Could not cancel appointment: {str(e)}"}

    def update_appointment(self, phone_number: str, new_start_iso: str, new_end_iso: Optional[str] = None, notes: Optional[str] = None):
        """Finds latest event for this phone number and updates it."""
        try:
            found = self.find_appointment(phone_number)
            if found.get("status") != "success":
                return found
            event_id = found["event_id"]
            service = build("calendar", "v3", credentials=self.creds)
            event = found["event"]

            start_dt = datetime.fromisoformat(new_start_iso)
            if start_dt.tzinfo is None:
                start_dt = start_dt.replace(tzinfo=TIMEZONE)
            end_dt = datetime.fromisoformat(new_end_iso) if new_end_iso else (start_dt + timedelta(hours=2))
            if end_dt.tzinfo is None:
                end_dt = end_dt.replace(tzinfo=TIMEZONE)

            event["start"] = {"dateTime": start_dt.isoformat()}
            event["end"] = {"dateTime": end_dt.isoformat()}
            if notes:
                event["description"] = f"{event.get('description', '')}\nUpdate Notes: {notes}"

            updated = service.events().update(calendarId=CALENDAR_ID, eventId=event_id, body=event).execute()
            return {
                "status": "success",
                "message": f"Appointment for {phone_number} updated to {start_dt.strftime('%A %I:%M %p')}.",
                "event_id": event_id,
            }
        except Exception as e:
            return {"status": "error", "message": f"Could not update appointment: {str(e)}"}
# ---------------- Example usage ----------------
if __name__ == "__main__":
    svc = GoogleCalendarService()

    async def main():
        # Test the async Mapbox verification
        address = "916 reno drive"
        #result = await svc.verify_address_with_mapbox(address)
        #print(json.dumps(result, indent=2))
        # You can chain other tests here too
        user_nl = "next business day block is true"
        print("Interpreting:", user_nl)
        slots = svc.get_available_slots(user_nl)
        print(json.dumps(slots, indent=2))
        number = "1234567890"
        #appt = svc.find_appointment(number)
        #print(json.dumps(appt, indent=2))

    asyncio.run(main())
    # Example 1: find available times for an input
    #user_nl = "next business day"
    """
    user_nl="next business day block is true"
    print("Interpreting:", user_nl)
    result = svc.get_available_slots(user_nl)
    print(json.dumps(result, indent=2))"""


