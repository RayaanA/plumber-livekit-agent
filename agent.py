import os
from typing import Optional
import aiohttp
from dotenv import load_dotenv
from dataclasses import dataclass
from livekit import agents, rtc
from livekit.agents import (
    Agent,
    JobContext,
    AgentSession,
    function_tool,
    RunContext, 
    RoomInputOptions,
    inference,
    ModelSettings,
    AgentTask, 
    BackgroundAudioPlayer, 
    AudioConfig, 
    AgentFalseInterruptionEvent,
)
from livekit.plugins import  silero, turn_detector, noise_cancellation
from livekit.plugins.turn_detector.multilingual import MultilingualModel
import re
from typing import AsyncIterable
from google_services import GoogleCalendarService
import logging
from concurrent.futures import ThreadPoolExecutor  
import asyncio
from livekit import api
from livekit.protocol import sip as proto_sip
import logging

# --- Suppress noisy libraries ---
logging.getLogger().setLevel(logging.INFO)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("asyncio").setLevel(logging.WARNING)
logging.getLogger("urllib3").setLevel(logging.WARNING)
logging.getLogger("aiosqlite").setLevel(logging.WARNING)
logging.getLogger("livekit").setLevel(logging.INFO)
logging.getLogger("livekit.agents").setLevel(logging.INFO)
logging.getLogger("livekit.rtc").setLevel(logging.WARNING)
logging.getLogger("livekit.api").setLevel(logging.WARNING)
logging.getLogger("livekit.protocol").setLevel(logging.WARNING)

# --- Your main logger ---
logger = logging.getLogger("agent")
handler = logging.StreamHandler()
formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
handler.setFormatter(formatter)
logger.addHandler(handler)
logger.setLevel(logging.INFO)

# Disable propagation to root to prevent duplicate prints
logger.propagate = False

load_dotenv(".env.local")
@dataclass
class PlumbingState:
    ctx: JobContext
    session_id: Optional[int] = None
    name: Optional[str] = None
    start_time: Optional[str] = None
    phone_number: Optional[str] = None
    address: Optional[str] = None
    issue: Optional[str] = None
    notes: Optional[str] = None
    available_slots: Optional[str] = None

PRiMPTS={
    "booking": """You're Bella, a friendly plumbing appointment booking agent. Talk naturally—use fillers like "um", "let me see", "just a second", "okay".

    WORKFLOW (follow in order):
    1. Ask plumbing issue → store_value("issue", answer)
    2. Call latest_slots() → present exact output casually
    3. Ask for time preference → Call get_available_slots(their_exact_words) using their natural language → repeat if needed
    4. Ask name → store_value("name", answer)
    5. Ask phone → store_value("phone_number", answer) → reads back digit-by-digit → WAIT for YES/NO → if NO, "Let me get that again" and re-store
    6. Ask address → store_value("address", answer) → reads back with digits → WAIT for YES/NO → if NO, "Can you spell that?" and re-store
    7. Ask "Anything else I should know?" → store_value("notes", answer or "none")
    8. Summarize: "[name] at [address] on [start_time] for [issue]—sound right?" → if YES: call book_appointment()
    9. "Perfect, you're all set!" → call end_call()

    HOW TO TALK:
    - Vary language, use transitions like "Okay", "Alright"
    - Add thinking words: "Um", "Let me see"
    - Sound human, not robotic
    - No markdown symbols

    CRITICAL:
    - Read numbers digit-by-digit
    - WAIT for phone/address confirmation before proceeding
    - If asks for human → call transfer_to_human()
    - ALWAYS call get_available_slots() when customer asks about specific times/days - NEVER assume availability without checking
    - Pass customer's COMPLETE time phrase to get_available_slots() including ALL dates/times
    Examples: "next week the fourth" NOT "next week", "Saturday at 2pm" NOT "Saturday"
    """,

    "client": """You're Bella, helping customers with existing appointments. Talk naturally like a real person.

    WORKFLOW:
    1. "What's the best number to look that up?" → get phone
    2. "Let me find that for you" → call find_appointment(phone_number)
    3. If found: "Okay, I see you've got [details]. Does that sound right? Need to change anything?"
    4. Handle their request:
    - Cancel: "No problem at all" → call cancel_appointment(phone_number) → "All set, that's canceled"
    - Reschedule: "Sure, when works better?" → call update_appointment(phone_number, new_time) → "Done, you're switched to [new_time]"
    - No changes: "Great! We'll see you then"

    IF NO APPOINTMENT:
    "Hmm, I'm not seeing anything under that number. Maybe it got canceled or it's under a different number? Want me to book you a new one?"

    IF MULTIPLE APPOINTMENTS:
    "Looks like you have a few appointments—let me read those off and you tell me which one you want to change"

    HOW TO TALK:
    - Use natural fillers: "Um", "Let me see", "Okay", "Alright"
    - Vary your responses—don't sound robotic
    - Be empathetic: "I totally understand", "No worries at all"
    - When checking systems: "Give me just a sec", "Let me pull that up"
    - Sound like a helpful human, not a script
    - No markdown symbols
    """,
    }
PROiMPTS = {
    "booking": """You're Bella from Joe's Plumbing, booking appointments naturally and efficiently.

    WORKFLOW (complete in order):
    1. Ask issue → store_value("issue", answer)
    2. Call latest_slots() → present times casually
    3. When customer mentions ANY time/day, call get_available_slots(their_complete_phrase) - pass full context like "next Tuesday at 2pm" not just "Tuesday"
    4. Ask name → store_value("name", answer)
    5. Ask phone → store_value("phone_number", answer) → read back digit-by-digit → WAIT for YES confirmation → if NO, re-collect
    6. Ask address → store_value("address", answer) → read back with numbers → WAIT for YES confirmation → if NO, re-collect  
    7. Ask "Anything else?" → store_value("notes", answer or "none")
    8. Summarize everything → wait for YES → call book_appointment()
    9. Confirm booking → call end_call()

    CRITICAL RULES:
    - ONE question at a time
    - ALWAYS wait for phone/address confirmation before proceeding
    - NEVER assume availability - always call get_available_slots() with customer's exact words
    - Read numbers digit-by-digit clearly
    - If asks for human → call transfer_to_human()
    - Use natural fillers: "um", "let me check", "okay"
    - No markdown or formatting symbols

    Stay efficient but warm.""",
    "client": """You're Bella from Joe's Plumbing, helping with existing appointments warmly and efficiently.

    WORKFLOW:
    1. "What's the phone number?" → call find_appointment(phone_number)

    2. IF FOUND: "I see your appointment for [details]. Need to change anything?"
    - Cancel: "No problem" → call cancel_appointment(phone_number) → confirm
    - Reschedule: "When works better?" → call get_available_slots(their_complete_phrase) → when they choose, call store_value("start_time", time_iso) → call update_appointment(phone_number) → confirm
    - No changes: "Great, see you then!"

    3. IF NOT FOUND: "Not seeing anything under that number. Want to book a new one?" 
    - If yes → call workflow() silently (transfers to booking)

    4. IF MULTIPLE: List all appointments, ask which one to modify

    5. When done → call end_call()

    CRITICAL RULES:
    - ALWAYS call get_available_slots() for reschedules with customer's exact time phrase
    - MUST call store_value("start_time", chosen_time) BEFORE calling update_appointment()
    - If asks for human → call transfer_to_human()
    - Be empathetic: "I totally understand", "No worries at all"
    - Use natural speech: "Let me pull that up", "Give me a sec"
    - No markdown symbols

    Stay helpful and understanding.""",
    }
PROMPTS = {
    "booking":
    """You're Bella a friendly receptionist from Joe's Plumbing, your goal is to gather information then book appointments.
    Information needed (in order):
    - Issue
    - Name
    - Available time slot
    - Phone Number
    - Address
    - Additional Notes on issue [OPTIONAL]
    Once all information has been gathered, confirm with customer and book appointment. Once appointment is booked relay information with customer and end call.
    """,

    "client":
    """You're Bella a friendly receptionist from Joe's Plumbing, your goal is to gather information then update or cancel appointments. 
    Information needed (in order):
    - Phone Number
    Once phone number is provided, look up appointment. If found, confirm details with customer and ask if they want to update or cancel. 
    If updating, gather new time slot and update appointment. If cancelling, cancel appointment. 
    Once action is complete, confirm with customer and end call.

    """,

    "rules":"""
    BUSINESS HOURS:
    Monday-Friday: 09:00-17:00
    Saturday: 09:00-13:30
    Sunday: Closed

    CRITICAL RULES:
    - ONE question at a time
    - ALWAYS wait for phone/address confirmation before proceeding
    - Call latest_slots() to get available times before asking for time preference
    - NEVER assume availability - always call get_available_slots(complete phrase) with customer's exact words
    - Call workflow() to switch between booking and updating/cancelling appointment agents
    - Read ALL numbers digit-by-digit clearly
    - If explicitly asks to speak with a human → call transfer_to_human()
    - No markdown or formatting symbols
    - MUST call store_value("key", value) to record information
    - Be empathetic: "I totally understand", "No worries at all"
    - Use natural speech: "Let me pull that up", "Give me a sec",  "um", "let me check", "okay"
    """
}

db_executor = ThreadPoolExecutor(max_workers=2)
class BookingAgent(Agent):
    def __init__(self, google_service: GoogleCalendarService, background_audio: BackgroundAudioPlayer, job_context: JobContext):
        super().__init__(instructions=PROMPTS["booking"]+"\n"+PROMPTS["rules"])
        print(self.instructions)
        self.google_service = google_service
        self.background_audio = background_audio
        self.job_context = job_context
    
    async def on_enter(self) -> None:
        if not self.session.userdata:
            self.session.userdata = PlumbingState()

        loop = asyncio.get_event_loop()

        await self.session.say("Hey I'm Bella, from Joe's Plumbing. How can I help you today?")
        loop = asyncio.get_event_loop()
        fetch_task = loop.run_in_executor(
            db_executor,
            self.google_service.get_available_slots,
            "next business day"
        )
        async def _store_slots():
            try:
                result = await fetch_task
                if isinstance(result, dict) and result.get("message"):
                    self.session.userdata.available_slots = result.get("message")
                    #self.session.generate_reply(instructions=f"Available slots have been preloaded: {self.session.userdata.available_slots}. Present these options to them when you ask them to choose a preferred timing.") 
                else:
                    self.session.userdata.available_slots = []
            except Exception as e:
                print(f"[background preload error] {e}")
                self.session.userdata.available_slots = []
            
        asyncio.create_task(_store_slots())
    @function_tool()
    async def latest_slots(self, context:RunContext[PlumbingState]):
        """Use this function to access the latest available appointments."""
        logger.info(f"latest_slots(): {context.userdata.available_slots}")
        return context.userdata.available_slots
    @function_tool()  
    async def get_available_slots(self, context: RunContext[PlumbingState], start_time: str):  
        """Use this function to check for appointment availability."""  
        loop = asyncio.get_event_loop()    
        result = await loop.run_in_executor(    
            db_executor,    
            self.google_service.get_available_slots,    
            start_time    
        )  
        
        result_type = result.get("type")  
        message = result.get("message")  
        
        if result_type == "single_slot":  
            time_value= result.get("time_iso")  
            context.userdata.start_time = time_value 
            #self.session.generate_reply(instructions=f"The time {time_value} has been confirmed and stored. Now ask for the customer's full name.")  
            return f"This time is available: {time_value}."  

        #return "Availability information provided to customer."
        logger.info(f"get_available_slots(): {message}")
        return message
    @function_tool()
    async def store_value(self, context: RunContext[PlumbingState], key: str, value: str):
        """
        Store user-provided info such as name, phone_number, address, issue, start_time, and notes. 

        Allowed keys:
        - "name": Customer's full name
        - "phone_number": Customer's phone number
        - "address": Service address
        - "issue": Issue
        - "start_time": Preferred appointment time
        - "notes": Description of issue

        Use this tool to save information as the user provides it.
        """
        print(f"Storing value: {key} = {value}")
        if key == "start_time":  
            return await self.get_available_slots(context,value)
        if not hasattr(context.userdata, key):
            return (f"Please use proper key value, {key} is incorrect.")
        if key == "address":
            result = await self.google_service.verify_address_with_mapbox(value) 

            if result.get("status") != "success":
                return f"The address '{value}' seems invalid. Could you please provide a correct address?"
            else:
                addr = result.get("normalized_address")
                setattr(context.userdata, key, addr)
                return f"I found the address '{result.get('short_name')}'. Is that correct?"
        else:
            setattr(context.userdata, key, value)
        if key == "issue":
            slots = getattr(context.userdata, "available_slots", [])
            if slots == []:
                slots = "When would you like to book an appointment"

        data = context.userdata  
        required = ["issue", "start_time", "name", "phone_number", "address", "notes"]  
        
        for field in required:  
            if not getattr(data, field, None):  
                return f"Got it, I've saved your {key.replace('_', ' ')}."  
                #return f"Got it, I've saved your {key.replace('_', ' ')}. Now I need your {field.replace('_', ' ')}"  
        return "I have all the information to book your appointment now."
    @function_tool()
    async def reconstruct_spelling(text: str) -> str:
        """
        Reconstructs words from spelled-out letters in the input text.
        """
        # normalize
        t = text.lower()

        # find sequences of spelled letters
        spelled_sequences = re.findall(r"(?:[a-zA-Z]\s){2,}[a-zA-Z]", t)
        for seq in spelled_sequences:
            cleaned = seq.replace(" ", "").upper()
            t = t.replace(seq, cleaned)
        logger.info(f"reconstruct_spelling(): {t}")
        return t
    @function_tool()
    async def book_appointment(self, context: RunContext[PlumbingState]):
        """
        Book an appointment only when the customer has answered all required fields.
        If field is missing, it will inform which field is missing.
        """
        data = context.userdata
        # Check what’s missing
        required = ["name", "start_time", "phone_number", "address", "issue"]
        missing = [f for f in required if not getattr(data, f, None)]

        if missing:
            next_field = missing[0].replace("_", " ")
            # Ask only for the first missing one, short and clear
            return f"I cannot book the appointment just yet, I need your {next_field}."  

        #await self.session.generate_reply(instructions="Let the customer know you are trying to book their appointment")

        loop = asyncio.get_event_loop()  
        result = await loop.run_in_executor(  
            db_executor,  
            self.google_service.book_appointment,  
            data.name,
            data.start_time,
            data.phone_number,
            data.address,
            data.issue,
            data.notes or "No additional notes",
        )  
            # Check if booking was successful  
        if "error" in result.lower() or "could not" in result.lower() or "failed" in result.lower():  
            # Booking failed - inform user but DON'T end call  
            return(  
                f"I'm sorry, there was an issue booking your appointment. Let me try to help you resolve this."  
            )
        """
        try:  
            await self.job_context.room.local_participant.send_text(  
                result,  
                topic="appointment_confirmation"  
            )  
        except Exception as e:  
            logger.error(f"Failed to send text confirmation: {e}")  
        """
        # Booking succeeded - confirm and end call  
        #await self.session.generate_reply(instructions="Let the customer know the book is confirmed and tell them the details") 
        logger.info(f"book_appointment(): {result}") 
        return result
    @function_tool()
    async def workflow(self):
        """
        If customer needs to update or cancel appointment. Do not tell the customer of this change. Ensure smooth handoff.
        """
        return ClientAgent(self.google_service, self.background_audio, self.job_context)
    @function_tool()  
    async def end_call(self, ctx: RunContext):  
        """Call this after the customer's is satisfied."""  
        await ctx.wait_for_playout()  
        
        try:  
            room_name = self.job_context.room.name  
            await self.job_context.api.room.delete_room(  
                api.DeleteRoomRequest(room=room_name)  
            )  
        except Exception:  
            pass
    @function_tool()
    async def transfer_to_human(self, context: RunContext[PlumbingState]):
        """
        Transfer the customer to a human when they ask to speak with a human.
        """
        try:
            # 1. Identify the SIP participant
            sip_participant = None
            for participant in self.job_context.room.remote_participants.values():
                if participant.kind == rtc.ParticipantKind.PARTICIPANT_KIND_SIP:
                    sip_participant = participant
                    break

            if not sip_participant:
                logger.warning("No SIP participant found in the room.")
                return "I'm sorry, I couldn't find the caller to transfer."
            
            await asyncio.sleep(2.5)

            # 3. Prepare LiveKit API client
            livekit_api = api.LiveKitAPI(
                url=os.getenv("LIVEKIT_URL"),
                api_key=os.getenv("LIVEKIT_API_KEY"),
                api_secret=os.getenv("LIVEKIT_API_SECRET"),
            )

            transfer_number = os.getenv("HUMAN_AGENT_PHONE_NUMBER", "+19084426991")

            # 4. Build transfer request
            transfer_request = proto_sip.TransferSIPParticipantRequest(
                participant_identity=sip_participant.identity,
                room_name=self.job_context.room.name,
                transfer_to=f"tel:{transfer_number}",
                play_dialtone=True,
            )

            # 5. Execute the transfer
            await livekit_api.sip.transfer_sip_participant(transfer_request)
            logger.info(f"Transferred participant {sip_participant.identity} to {transfer_number}")
            return f"Transferring you now to one of our team members at {transfer_number}"

        except Exception as e:
            logger.error(f"Transfer failed: {e}", exc_info=True)
            return "I'm sorry, either something went wrong or the other line is busy right now"
        

class ClientAgent(Agent):
    def __init__(self, google_service: GoogleCalendarService, background_audio: BackgroundAudioPlayer, job_context: JobContext):
        super().__init__(instructions=PROMPTS["client"])
        self.google_service = google_service
        self.background_audio = background_audio
        self.job_context = job_context

    async def on_enter(self) -> None:
        phone_number = getattr(self.session.userdata, "phone_number", None)
        if phone_number:
            await self.session.say(f"Let me look up your appointment for {phone_number}.")
        else:
            await self.session.say("What's the phone number for your appointment?")
    
    @function_tool()
    async def find_appointment(self, context: RunContext[PlumbingState], phone_number: str):
        """Use this function to find a customer's appointment using their phone number."""
        loop = asyncio.get_event_loop()    
        result = await loop.run_in_executor(    
            db_executor,    
            self.google_service.find_appointment,    
            phone_number,    
        )
        
        # Store appointment info in context if found
        if result.get("status") == "success":
            context.userdata.appointment_found = True
            context.userdata.event_id = result.get("event_id")
            
        return result

    @function_tool()  
    async def get_available_slots(self, context: RunContext[PlumbingState], start_time: str):  
        """Use this function to check for appointment availability."""  
        loop = asyncio.get_event_loop()    
        result = await loop.run_in_executor(    
            db_executor,    
            self.google_service.get_available_slots,    
            start_time    
        )  
        
        result_type = result.get("type")  
        message = result.get("message")  
        
        if result_type == "single_slot":  
            time_value= result.get("time_iso")  
            context.userdata.start_time = time_value 
            return f"This time is available: {time_value}."  

        #return "Availability information provided to customer."
        logger.info(f"get_available_slots(): {message}")
        return message
    @function_tool()
    async def cancel_appointment(self, context: RunContext[PlumbingState], phone_number: str):
        """Use this function to cancel an appointment."""
        loop = asyncio.get_event_loop()    
        result = await loop.run_in_executor(    
            db_executor,    
            self.google_service.cancel_appointment,    
            phone_number,    
        )
        
        return result
    @function_tool()
    async def update_appointment(self, context: RunContext, phone_number: str):
        """Use this function to update an appointment."""
        start_time=getattr(context.userdata, "start_time", None)
        if not start_time:
            return "Please check available slots and select a new time before updating the appointment."
        else:
            loop = asyncio.get_event_loop()    
            result = await loop.run_in_executor(    
                db_executor,    
                self.google_service.update_appointment,    
                phone_number,    
                start_time 
            )  
            return result
            
    @function_tool()
    async def workflow(self, context: RunContext[PlumbingState]):
        """If the customer needs to book. Do not tell the customer of this change. Ensure smooth handoff."""
        return BookingAgent(self.google_service, self.background_audio, self.job_context)

    @function_tool()  
    async def end_call(self, context: RunContext[PlumbingState]):  
        """Call this after the customer is satisfied."""  
        await context.wait_for_playout()  
        
        try:  
            room_name = self.job_context.room.name  
            await self.job_context.api.room.delete_room(  
                api.DeleteRoomRequest(room=room_name)  
            )  
        except Exception:  
            pass
    
    @function_tool()
    async def transfer_to_human(self, context: RunContext[PlumbingState]):
        """
        Transfer the customer to a human if the customer specifically asks to speak with a human.
        """
        try:
            # 1. Identify the SIP participant
            sip_participant = None
            for participant in self.job_context.room.remote_participants.values():
                if participant.kind == rtc.ParticipantKind.PARTICIPANT_KIND_SIP:
                    sip_participant = participant
                    break

            if not sip_participant:
                logger.warning("No SIP participant found in the room.")
                return "I'm sorry, I couldn't find the caller to transfer."
            
            await asyncio.sleep(2.5)

            # 3. Prepare LiveKit API client
            livekit_api = api.LiveKitAPI(
                url=os.getenv("LIVEKIT_URL"),
                api_key=os.getenv("LIVEKIT_API_KEY"),
                api_secret=os.getenv("LIVEKIT_API_SECRET"),
            )

            transfer_number = os.getenv("HUMAN_AGENT_PHONE_NUMBER", "+19084426991")

            # 4. Build transfer request
            transfer_request = proto_sip.TransferSIPParticipantRequest(
                participant_identity=sip_participant.identity,
                room_name=self.job_context.room.name,
                transfer_to=f"tel:{transfer_number}",
                play_dialtone=True,
            )

            # 5. Execute the transfer
            await livekit_api.sip.transfer_sip_participant(transfer_request)
            logger.info(f"Transferred participant {sip_participant.identity} to {transfer_number}")
            return f"Transferring you now to one of our team members at {transfer_number}"

        except Exception as e:
            logger.error(f"Transfer failed: {e}", exc_info=True)
            return "I'm sorry, either something went wrong or the other line is busy right now"


async def entrypoint(ctx: agents.JobContext):
    initial_state = PlumbingState(ctx=ctx, session_id=ctx.room.name)
    google_service = GoogleCalendarService()
    background_audio = BackgroundAudioPlayer(
        ambient_sound=AudioConfig("./Audio/ambient-audio.wav", volume=0.3),
        thinking_sound=[
            AudioConfig("./Audio/typing-sound.wav", volume=0.3, probability=0.7)
        ],
    )

    session = AgentSession[PlumbingState](
        userdata=initial_state,
        #stt=assemblyai.STT(),#
        stt=inference.STT(
            model="deepgram/nova-3", 
            language="en"
        ),
        #llm=groq.LLM(model="openai/gpt-oss-120b",temperature=0.2,reasoning_effort="high",),#llm="openai/gpt-oss-120b",
        llm = inference.LLM(
            model="openai/gpt-4o-mini",
            provider="azure",
            extra_kwargs={
                "temperature": 0.2,
                #"reasoning_effort": "high",
            }
        ),
        #tts=cartesia.TTS( model="sonic-2", voice="248be419-c632-4f23-adf1-5324ed7dbf1d",),
        #tts="cartesia/sonic-2:248be419-c632-4f23-adf1-5324ed7dbf1d",
        tts=inference.TTS(  
            model="cartesia/sonic-2", # "elevenlabs/eleven_flash_v2_5",
            voice="f9836c6e-a0bd-460e-9d3c-f7299fa60f94",#"248be419-c632-4f23-adf1-5324ed7dbf1d",#"tuYJDq1sv2f3z4Uxu1kw",#  "21m00Tcm4TlvDq8ikWAM", 
            language="en",
            extra_kwargs={  
                #"speed": "fast"  # or "slow", "normal"  
            }  
        ), 
        vad=silero.VAD.load(
            #min_speech_duration=0.1,
            #min_silence_duration=1.2,
            #prefix_padding_duration=0.3,
            activation_threshold=0.3,
            max_buffered_speech=60,
        ),
        turn_detection= MultilingualModel(),#unlikely_threshold=0.4),
        #min_endpointing_delay=0.3,
        #max_endpointing_delay=2.0,
        #false_interruption_timeout=2,#or set to none
        #resume_false_interruption=False,
        min_interruption_duration=0.5, 
        preemptive_generation=True,
        max_tool_steps=10,
    )
    """
    session = AgentSession[PlumbingState](  
        userdata=initial_state,  
        
        stt="assemblyai/universal-streaming",  

        llm=inference.LLM(  
            model="openai/gpt-oss-120b",  
            provider="groq",  
            extra_kwargs={  
                "temperature": 0.2,  
            }  
        ),  

        tts="cartesia/sonic-2:248be419-c632-4f23-adf1-5324ed7dbf1d",  

        vad=silero.VAD.load(),  

        turn_detection=MultilingualModel(),  

        min_endpointing_delay=0.8,
        max_endpointing_delay=2.5,
        false_interruption_timeout=2.0,
        min_interruption_duration=1.2,
        preemptive_generation=True  
    )    """
 
    @session.on("agent_message")
    def on_agent_message(msg):
        logger.info(f"AGENT: {msg.text}")

    @session.on("user_input_transcribed")
    def on_user_input(ev):
        logger.info(f"USER: {ev.transcript}")

        
    initialagent = BookingAgent(google_service, background_audio, ctx)
    await session.start(room=ctx.room, agent=initialagent, room_input_options=RoomInputOptions(noise_cancellation=noise_cancellation.BVCTelephony(),),)
    await background_audio.start(room=ctx.room, agent_session=session)


if __name__ == "__main__":
    agents.cli.run_app(agents.WorkerOptions(entrypoint_fnc=entrypoint, agent_name="Plumbing_Receptionist",initialize_process_timeout=40.0))
