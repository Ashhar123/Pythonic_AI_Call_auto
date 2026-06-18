import os
import json
import wave
import pyaudio
import asyncio
import pygame
import edge_tts
import numpy as np
from groq import Groq
from pydantic import BaseModel, Field
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Initialize Free Groq Client safely
# Pulls from environment variable first, falls back to string literal if provided
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "Enter groq API")
client = Groq(api_key=GROQ_API_KEY)

# Initialize pygame mixer for fast, clean audio playback
pygame.mixer.init()

# =========================================================
# DYNAMIC CUSTOMER SUPPORT KNOWLEDGE BASE (TEXT FILE READY)
# =========================================================
# Default sample matrix. To make it dynamic for your clients, save facts to 'client_knowledge.txt'
COMPANY_DATA = {
    "product_name": "SaaSFlow CRM Pro",
    "pricing": "Our pricing is 7,999 INR per month for up to 10 team members. We also offer an annual plan at 75,000 INR which saves you nearly 20,000 INR.",
    "setup_time": "Standard setup takes under 24 hours. Our automated onboarding wizard handles 90% of the migration instantly.",
    "refund_policy": "We provide a 14-day money-back guarantee. If you don't save time or see value within two weeks, we give you a full refund, no questions asked.",
    "integrations": "We integrate flawlessly with WhatsApp Business API, HubSpot, Gmail, Shopify, and Zapier.",
    "support": "Every plan includes 24/7 priority human fallback support over Slack and WhatsApp."
}

def retrieve_company_fact(user_query: str) -> str:
    """Dynamically reads client knowledge base and pulls the most relevant support rule."""
    file_path = "client_knowledge.txt"
    
    # Check if a custom client file exists; if not, use standard baseline facts
    if os.path.exists(file_path):
        with open(file_path, "r", encoding="utf-8") as f:
            facts = [line.strip() for line in f.readlines() if line.strip()]
    else:
        facts = list(COMPANY_DATA.values())
        
    if not facts:
        return "\nVERIFIED BRAND FACTS TO USE: Focus generally on being deeply helpful, validating their technical needs, and maintaining calm composure."

    vectorizer = TfidfVectorizer().fit_transform([user_query] + facts)
    vectors = vectorizer.toarray()
    
    user_vector = vectors[0:1] 
    fact_vectors = vectors[1:]
    
    cosine_matrix = cosine_similarity(user_vector, fact_vectors)
    best_match_idx = cosine_matrix.argmax()
    highest_score = cosine_matrix[0][best_match_idx]  # Secure row 0 index access
    
    if highest_score > 0.15:
        return f"\nVERIFIED BRAND FACTS TO USE: {facts[best_match_idx]}"
    return "\nVERIFIED BRAND FACTS TO USE: Focus generally on being deeply helpful, validating their technical needs, and maintaining calm composure."


# =========================================================
# SYSTEM ANALYTICS LAYER (UPDATED FOR SUPPORT BUSINESS)
# =========================================================
class ConversationState(BaseModel):
    customer_sentiment: str = Field(description="Frustrated, Satisfied, Confused, Patient, or Angry.")
    urgency_score: int = Field(description="Scale of 1-10 of how critical the user's issue is.")
    core_issue_category: str = Field(description="Billing, Technical Bug, Product Inquiry, Account Access, or Unknown.")
    resolution_status: str = Field(description="Resolved, In-Progress, or Needs Human Escalation.")
    predicted_next_user_action: str = Field(description="What the user will likely ask or do next.")
    recommended_support_tactic: str = Field(description="Instructions for the AI on how to handle the customer's mood emotionally.")


def record_smart_audio(filename="live_input.wav", threshold=1000, silence_duration=1.2):
    """Listens continuously with live visual feedback and adaptive threshold cutoff."""
    chunk = 1024
    sample_format = pyaudio.paInt16
    channels = 1
    fs = 44100

    p = pyaudio.PyAudio()
    stream = p.open(format=sample_format, channels=channels, rate=fs,
                    frames_per_buffer=chunk, input=True)
    
    print("\n🟢 [READY] Listening... Start speaking when you are ready.")
    
    frames = []
    has_spoken = False
    silent_chunks = 0
    max_silence_chunks = int((fs / chunk) * silence_duration)

    while True:
        try:
            data = stream.read(chunk, exception_on_overflow=False)
            audio_data = np.frombuffer(data, dtype=np.int16)
            amplitude = np.abs(audio_data).mean()

            # Terminal visual telemetry
            if has_spoken:
                print(f"🎤 Recording... Live Mic Volume: {amplitude:.0f} / Cutoff Threshold: {threshold}  ", end="\r")
            else:
                print(f"🟢 Waiting for speech... Live Mic Volume: {amplitude:.0f} / Trigger Threshold: {threshold}  ", end="\r")

            # Detect if user started talking
            if amplitude > threshold:
                if not has_spoken:
                    print("\n🎤 [RECORDING] Threshold crossed! Capturing customer voice...")
                    has_spoken = True
                silent_chunks = 0
            else:
                if has_spoken:
                    silent_chunks += 1

            if has_spoken:
                frames.append(data)

            # Auto cut-off if user stops talking
            if has_spoken and silent_chunks > max_silence_chunks:
                print("\n🛑 [STOPPED] Silence detected. Processing speech data...")
                break
        except Exception as e:
            print(f"\n⚠️ Recording error: {e}")
            break

    stream.stop_stream()
    stream.close()
    p.terminate()

    wf = wave.open(filename, 'wb')
    wf.setnchannels(channels)
    wf.setsampwidth(p.get_sample_size(sample_format))
    wf.setframerate(fs)
    wf.writeframes(b''.join(frames))
    wf.close()


async def speak_with_natural_expression(text_to_speak):
    """Converts text into a highly realistic, expressive human voice using Azure engines."""
    print(f"\n🔊 [AI ASSISTANT]: {text_to_speak}")
    
    voice_character = "en-US-ChristopherNeural"
    communicate = edge_tts.Communicate(text_to_speak, voice_character, rate="+5%", pitch="+0Hz")
    
    temp_filename = "expressive_ai_voice.mp3"
    await communicate.save(temp_filename)
    
    pygame.mixer.music.load(temp_filename)
    pygame.mixer.music.play()
    
    while pygame.mixer.music.get_busy():
        await asyncio.sleep(0.1)
        
    pygame.mixer.music.unload()
    try:
        os.remove(temp_filename)
    except Exception:
        pass


async def run_live_voice_loop():
    """Main execution block managing context memory, business injection, and smart speech loops."""
    chat_history = []
    print("💼 Inbound Customer Support AI Automation Engine Active.")
    
    initial_greeting = "Hello, thanks for calling SaaSFlow CRM Pro Support Desk. How can I assist you with your setup, billing, or technical account needs today?"
    await speak_with_natural_expression(initial_greeting)

    while True:
        # 1. Smart record
        record_smart_audio("live_input.wav")
        
        # 2. Transcribe voice file via Groq Whisper
        try:
            with open("live_input.wav", "rb") as file:
                transcription = client.audio.transcriptions.create(
                    file=("live_input.wav", file.read()),
                    model="whisper-large-v3",
                    response_format="verbose_json"
                )
            user_text = transcription.text
        except Exception as e:
            print(f"⚠️ Audio processing error: {e}")
            continue

        if not user_text.strip() or len(user_text.strip()) < 2:
            print("💤 Room noise filtered. Listening for clear speech input.")
            continue

        print(f"\n💬 [CUSTOMER]: \"{user_text}\"")
        
        # Strip punctuation for cleaner exit command checking
        clean_text = user_text.lower().strip().replace('.', '').replace('!', '')
        if clean_text in ["exit", "goodbye", "quit"]:
            await speak_with_natural_expression("Thank you for contacting support. Your ticket log has been preserved. Have a wonderful day!")
            break

        chat_history.append({"role": "user", "content": user_text})

        # 3. Query local company database or text knowledge matrix
        matched_company_fact = retrieve_company_fact(user_text)

        # 4. Calculate predictive behavioral support metrics using Pydantic Schema
        schema_json = json.dumps(ConversationState.model_json_schema(), indent=2)
        analysis_prompt = (
            "You are an advanced diagnostic customer support analysis engine. Analyze the complete conversation history. "
            "Determine the user's emotional sentiment, urgency level, issue category, and escalation status. "
            f"Return your analysis strictly as a valid json object matching this schema:\n{schema_json}"
        )

        try:
            completion = client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=[{"role": "system", "content": analysis_prompt}] + chat_history,
                response_format={"type": "json_object"},
            )
            raw_content = completion.choices[0].message.content
            json_data = json.loads(raw_content)
            
            # Updated live terminal telemetry layout for support dashboards
            print(f"\n📈 [LIVE SUPPORT TELEMETRY]:")
            print(f"   - Customer Mood: {json_data.get('customer_sentiment')} (Urgency: {json_data.get('urgency_score')}/10)")
            print(f"   - Category: {json_data.get('core_issue_category')} | Status: {json_data.get('resolution_status')}")
            print(f"   - Tactic Provided: {json_data.get('recommended_support_tactic')}")
        except Exception as e:
            print(f"⚠️ Telemetry processing error: {e}")
            json_data = {}

        # 5. Generate the humanized empathetic support response text
        system_prompt = f"""
        You are a highly professional, patient, and deeply empathetic human customer support specialist for SaaSFlow CRM Pro.
        Your tone must sound warm, helpful, casual, and fluid. Never sound mechanical or robotic. Use short sentences.
        
        CRITICAL BUSINESS TRUTH TO ENFORCE:
        {matched_company_fact}
        
        LIVE TICKET METRICS:
        - Customer State: {json_data.get('customer_sentiment', 'Neutral')}
        - Ticket Urgency: {json_data.get('urgency_score', 3)}/10
        - Strategic Guidance: {json_data.get('recommended_support_tactic', 'Be clear and patient')}
        
        INSTRUCTION: Answer their core issue using ONLY the verified brand facts provided above. 
        If their customer_sentiment is 'Angry' or their urgency_score is 8 or higher, actively validate their frustration, de-escalate, and tell them you are marking this ticket for immediate human review.
        Keep your overall response under 3 sentences for fluid phone conversations.
        """

        try:
            response = client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                temperature=0.75,
                messages=[{"role": "system", "content": system_prompt}] + chat_history
            )
            ai_reply_text = response.choices[0].message.content
        except Exception as e:
            print(f"⚠️ Response generation error: {e}")
            ai_reply_text = "I want to make sure your system functions smoothly. Let me verify that connection detail for you. What specific account email are we tracking?"
            
        # 6. Append AI response to history and speak
        chat_history.append({"role": "assistant", "content": ai_reply_text})
        await speak_with_natural_expression(ai_reply_text)

if __name__ == "__main__":
    try:
        asyncio.run(run_live_voice_loop())
    except KeyboardInterrupt:
        print("\n🛑 Support Voice Engine Terminated gracefully by Admin.")