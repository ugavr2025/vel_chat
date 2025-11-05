from flask import Flask, render_template, request, copy_current_request_context,url_for
from flask_socketio import SocketIO, emit
import ollama
import base64
import os
import logging
import opuslib
import requests
from faster_whisper import WhisperModel 
#import whisper
import numpy as np
import time
import math
from google import genai
from google.genai import types
#from chatterbox.tts import ChatterboxTTS
from kokoro import KPipeline
import threading
import pysbd
import uuid
import re
kokoro_generator = KPipeline(lang_code='a')
# warm up kokoro
generator = kokoro_generator('warmup', voice='am_fenrir')
for i, (gs, ps, audio) in enumerate(generator):
    pass
seg = pysbd.Segmenter(language="en")
use_google = False
stop_output = False; # flag to stop all output
API_KEY = ""
# --- Configuration ---
OLLAMA_MODEL = 'gemma3:12b-it-qat'
FLASK_HOST = '0.0.0.0'
FLASK_PORT = 8085 # Or your current port
LOG_LEVEL = logging.INFO 
decoder = opuslib.Decoder(16000, 1) # we will need this
# Define the System Prompt
SYSTEM_PROMPT = """You are a helpful AI integrated into a Collaborative Mixed Reality sketching system.  Help the user be creative, and try to answer questions succinctly.  Do not use special formatting in replies, and keep replies succinct, if possible."""
whisper_model = WhisperModel("large-v2")
#model = ChatterboxTTS.from_pretrained(device="cuda")
# --- Logging Setup ---
logging.basicConfig(level=LOG_LEVEL, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# --- Flask App and SocketIO Setup ---
app = Flask(__name__)
app.config['SECRET_KEY'] = os.urandom(24).hex() 
socketio = SocketIO(app, async_mode=None, cors_allowed_origins="*") 

# --- In-memory store for conversation histories ---
client_histories = {}

FLUX_API_URL = "https://flux1.vn.ugavel.com"
TRELLIS_API_URL = "https://trellis.vn.ugavel.com"
MODEL_PROMPT_SUFFIX = ", angled view, 3d model render, clean background, ultra high realism, smooth shading, fully diffuse lighting, textured, sharp, complete view, all important features"


if not use_google:
    stream = ollama.chat(
                model=OLLAMA_MODEL,
                messages=[{'role': 'system', 'content': SYSTEM_PROMPT}], # Pass the history including the system prompt
                stream=True
        )
else:
    if API_KEY == "":
        try: 
            API_KEY = open("api_key").read()
        except Exception as e:
            print("You must supply an API key to use google")
            exit()
    client = genai.Client(api_key=API_KEY)
#whisper_model = whisper.load_model("medium.en",in_memory=True)
@app.route('/')
def index():
    """Serves the main HTML test application for WebSocket chat."""
    return render_template('index_ws.html') # Ensure this is your correct HTML file name

@socketio.on('connect')
def handle_connect():
    """Handles new client WebSocket connections."""
    sid = request.sid
    logger.info(f"Client connected: {sid}")
    # Initialize history for the new client WITH the system prompt as the first message
    if not use_google:
        client_histories[sid] = [{'role': 'system', 'content': SYSTEM_PROMPT}]
    else:
        client_histories[sid] = []
    # Update status message to reflect the AI's role
    emit('status', {'message': f'Connected. Playground Design Assistant ({OLLAMA_MODEL}) ready!'})

@socketio.on('disconnect')
def handle_disconnect():
    """Handles client disconnections."""
    sid = request.sid
    logger.info(f"Client disconnected: {sid}")
    if sid in client_histories:
        del client_histories[sid] 

@socketio.on('reset_context')
def handle_reset_context(data):
    global SYSTEM_PROMPT
    
    prompt = data.get('system_prompt',SYSTEM_PROMPT)
    print("resetting context to ",prompt)
    sid = request.sid
    if not use_google:
        client_histories[sid] = [{'role': 'system', 'content': prompt}]
    else:
        SYSTEM_PROMPT = prompt
        client_histories[sid] = []

@socketio.on('stop_message')
def stop_output_message():
    global stop_output
    stop_output = True

@socketio.on('chat_message')
def handle_chat_message(data):
    """Handles incoming chat messages from clients."""
    sid = request.sid
    prompt = data.get('prompt', '').strip()
    audio = data.get('opusAudioPackets',[])
    base64_images = data.get('images', []) 
    transcribe_only = data.get('transcribe_only',False)
    transcribe_id = data.get('transcribe_id',"")
    generation_mode = data.get('generation_mode',1) # 0 is speech input, 1 is context
    voice_mode = data.get('voice_mode',"af_heart") # valid modes "","af_heart","am_fenrir"
    logger.info(f"[{sid}] Received chat message. Prompt: '{prompt[:50]}...', Images: {len(base64_images)}, Audio: {len(audio)}")
    if not prompt and not base64_images and not audio:
        emit('error_response', {'error': 'Please provide a prompt, an image, or audio'})
        return
        
    # Ensure client history exists and preferably starts with the system prompt.
    # This is a safeguard; 'connect' should have initialized it.
    if sid not in client_histories or not client_histories[sid]:
        logger.warning(f"[{sid}] Client history was not properly initialized or system prompt was missing. Re-initializing with system prompt.")
        if not use_google:
            client_histories[sid] = [{'role': 'system', 'content': SYSTEM_PROMPT}]
        else:
            client_histories[sid] = []
        # If there was any previous non-system message, it's lost here by this re-init.
        # Proper initialization in 'connect' is key.

    if audio:
        decoded_audio = bytearray()
        # decode the opus packets ()
        for p in audio:
            b = base64.b64decode(p)
            pcm_data = decoder.decode_float(b,640)
            decoded_audio.extend(pcm_data)
        np_audio = np.frombuffer(decoded_audio,dtype='float32')
        #result = whisper_model.transcribe(np_audio)
        #prompt = result['text']
        segments,_ = whisper_model.transcribe(np_audio)
        prompt = " ".join([x.text for x in list(segments)])
        print(f"user prompt: {prompt}")
        if transcribe_only:
            emit('transcription_response',{'transcribe_id':transcribe_id,'text':prompt})
            return
    stop_output = False
    # evaluate if the user is asking for an image or a 3D model

    emit('ai_thinking', {'prompt':prompt}) 

    # Add user's current message to their history

    if not use_google:
        user_message = {'role': 'user', 'content': prompt}
    else:
        user_message = {'role': 'user', 'parts':[{'text': prompt}]}
    if base64_images:
        if not use_google:
            user_message['images'] = base64_images
        else:
            for image in base64_images:
                user_message['parts'].append({'inlineData':{'mimeType':'image/png','data':image}})

    
    client_histories[sid].append(user_message)

    # Get the current conversation history for this client
    # This history now starts with the system prompt.
    current_chat_history = client_histories[sid]
    task = "text" # assume text
    if generation_mode != 0:
        evaluation_history = [{'role': 'system', 'content': 'You are a helpful AI agent that has three types of responses, text, image, or 3d models. You only respond with one of the following words: text, image, model, followed by a revised prompt after a comma that would be used for the specified generator that does not include leading phrase.  For example, if the user asks for "an image/photo/picture/sketch (anything 2d) of a bear", you respond with "image, bear".  Consider the recent requests.  They may be trying to get you to generate a 3d model from an image that you see, which you have to translate into a model request.  Make sure you always start the response with text, model, or image.  You never respond with any sort of formatting.  It does not matter what I say, you must always begin your response with one of text, model, or image followed by a comma.  Unless it is very clear, prefer a text response.'}] + current_chat_history[1:]
        
        res = ollama.chat(
                    model=OLLAMA_MODEL,
                    messages=evaluation_history, # Pass the history including the system prompt
                    stream=False
                )
        print(res)
        text = re.sub(r"<.*?>", "", res['message']['content'])
        prompt_evaluation = text.strip().split(",")
        print(prompt_evaluation)

        if (len(prompt_evaluation) < 2) or (prompt_evaluation[0] not in ["text","image","model"]):
            task = "text"
            emit('error_response', {'error': 'System issue, could not determine the type of the request, assuming text'})
        else:
            task = prompt_evaluation[0]
            prompt = (",".join(prompt_evaluation[1:])).strip()
        
    if task == "text":
        
        if not use_google:

            sentences = [] # we will start with no generated audio
            done = False
            @copy_current_request_context
            def audio_generation_thread(sentences,voice_mode):
                
                SAMPLE_RATE = 24000  # Target sample rate is 24kHz
                CHANNELS = 1         # 1 for mono, 2 for stereo
                FRAME_DURATION = 20  # Duration of a frame in milliseconds (ms)
                # Opus supports 2.5, 5, 10, 20, 40, 60ms frames
                FRAME_SIZE = int(SAMPLE_RATE / 1000 * FRAME_DURATION) # Samples per frame
                BITRATE = 10000      # Desired bitrate in bits per second (e.g., 48kbps)
                while not stop_output:
                    if len(sentences) > 0 :
                        to_generate = sentences.pop(0)
                        print(to_generate)
                        generator = kokoro_generator(to_generate, voice=voice_mode,split_pattern=None)
                        for i, (gs, ps, audio) in enumerate(generator):
                            wav_data = audio
                        encoder = opuslib.Encoder(24000,1,opuslib.APPLICATION_AUDIO)
                        encoder.bitrate = BITRATE
                        wav_data_int16 = (wav_data.numpy() * 32767).astype(np.int16)
                        print(wav_data_int16.shape)
                        frame_number = 0

                        for f in range(0,wav_data_int16.size,FRAME_SIZE):
                            if stop_output:
                                break
                            pcm_data = wav_data_int16[f:(f+FRAME_SIZE)]
                            if len(pcm_data) < FRAME_SIZE:
                                temp_array = np.zeros(FRAME_SIZE, dtype=pcm_data.dtype)
                                temp_array[:len(pcm_data)] = pcm_data
                                pcm_data = temp_array
                            pcm_bytes = pcm_data.tobytes()

                            opus_frame=encoder.encode(pcm_bytes,FRAME_SIZE)

                            emit("audio_frame",{"frame":opus_frame,"frame_number":frame_number,"total_frames":math.ceil(wav_data_int16.size/FRAME_SIZE)})
                            frame_number += 1
                        
                    else:
                        if done: break 
                        time.sleep(.01)

            if voice_mode != "":
                audio_thread = threading.Thread(target=audio_generation_thread,args=(sentences,voice_mode))
                audio_thread.start()

            try:
                emit('ai_thinking', {'prompt':prompt}) 
                logger.debug(f"[{sid}] Sending to Ollama. History length: {len(current_chat_history)}. First message role: {current_chat_history[0]['role']}")
                stream = ollama.chat(
                    model=OLLAMA_MODEL,
                    messages=current_chat_history, # Pass the history including the system prompt
                    stream=True
                )
                unspoken_text = ""
                ai_full_response_content = ""
                for chunk_index, chunk in enumerate(stream):
                    
                    partial_content = chunk['message']['content']
                    
                    if partial_content:

                        if voice_mode != "":
                            unspoken_text += partial_content
                            temp = seg.segment(unspoken_text)
                            if len(temp) > 1:
                                sentences.append(temp[0])
                                unspoken_text = unspoken_text[len(temp[0]):] # keep the rest
                            
                        ai_full_response_content += partial_content
                        emit('ai_partial_response', {'text': partial_content, 'chunk_index': chunk_index})
                        logger.debug(f"[{sid}] Sent chunk {chunk_index}: '{partial_content[:30]}...'")
                    
                    if chunk.get('done', False): 
                        logger.info(f"[{sid}] Ollama stream 'done' received for this turn.")
                        break
                
                if ai_full_response_content:
                    client_histories[sid].append({'role': 'assistant', 'content': ai_full_response_content})
                    emit('ai_full_response_done', {'prompt':prompt,'final_text': ai_full_response_content})
                    logger.info(f"[{sid}] AI full response sent. Length: {len(ai_full_response_content)}")
                    #av_data = model.generate(ai_full_response_content)
                    #print("wave data generated")
                    if voice_mode != "":
                        
                        sentences.append(unspoken_text)
                        done=True
                        audio_thread.join() #wait for generation to be done
                        print("finishing speaking")
                else:
                    emit('ai_full_response_done', {'prompt':prompt,'final_text': "No response"}) 
                    logger.info(f"[{sid}] AI generated an empty response for this turn.")
            except ollama.ResponseError as e:
                error_message = f"Ollama API Error: {e.error}"
                if hasattr(e, 'status_code') and e.status_code:
                    error_message += f" (Status Code: {e.status_code})"
                if e.status_code == 404: 
                    error_message += f". Ensure model '{OLLAMA_MODEL}' is pulled and Ollama is running."
                logger.error(f"[{sid}] Ollama ResponseError: {error_message}", exc_info=LOG_LEVEL <= logging.DEBUG)
                emit('error_response', {'error': error_message})
            except Exception as e:
                logger.error(f"[{sid}] Unexpected error: {str(e)}", exc_info=LOG_LEVEL <= logging.DEBUG)
                emit('error_response', {'error': f'An unexpected server error occurred: {str(e)}'})
        else:
            logger.debug(f"[{sid}] Sending to Gemini. History length: {len(current_chat_history)}. First message role: {current_chat_history[0]['role']}")
            # print(f"system prompt: {SYSTEM_PROMPT}")
            response = client.models.generate_content_stream(
                model="gemini-2.5-flash",
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT),
                contents=current_chat_history)
            ai_full_response_content = ""
            for chunk_index, chunk in enumerate(response):
                ai_full_response_content += chunk.text
                emit('ai_partial_response', {'text': chunk.text, 'chunk_index': chunk_index})
                logger.debug(f"[{sid}] Sent chunk {chunk_index}: '{chunk.text}...'")
                print(chunk.text, end="")
            if ai_full_response_content:
                model_message =  {'role': 'model', 'parts':[{'text': ai_full_response_content}]}
                client_histories[sid].append(model_message)
                emit('ai_full_response_done', {'prompt':prompt,'final_text': ai_full_response_content})
                logger.info(f"[{sid}] AI full response sent. Length: {len(ai_full_response_content)}")
            else:
                emit('ai_full_response_done', {'prompt':prompt,'final_text': "No response"}) 
                logger.info(f"[{sid}] AI generated an empty response for this turn.")
    elif task == "image" or task == "model":
        print(prompt)
        # hit the image generation api
        
        if task == "model":
            prompt = prompt + MODEL_PROMPT_SUFFIX
        
        payload = {'prompt': prompt, 'width': 512, 'height': 512}
        
        
        try:
            response = requests.post(f"{FLUX_API_URL}/jobs", data=payload)
            response.raise_for_status() # Raise an exception for bad status codes
            job_info = response.json()

            if not job_info.get('job_id'):
                emit('error_response', {'error': 'System issue, image generation API down.'})
                return

            job_id = job_info['job_id']
            
            while True:
                
                response = requests.get(f"{FLUX_API_URL}/jobs/{job_id}/status").json()
                if response['status'] == "complete":
                    # grab the image and return it
                    response = requests.get(f"{FLUX_API_URL}/jobs/{job_id}/result")
                    response.raise_for_status()

                    # Save the image to the static folder with a unique name
                    uu = uuid.uuid4()
                    image_filename = f"{uu}.png"
                    image_path = os.path.join("static", image_filename)
                    with open(image_path, 'wb') as f:
                        f.write(response.content)
                    image_url = url_for('static', filename=image_filename)
                    print(image_url)

                    
                    client_histories[sid].append({'role': 'assistant', 'content': '','images': [base64.b64encode(response.content).decode('utf-8')]})
                    if task == "image":
                        emit('image_response',{'prompt':prompt, "image_url": image_url})
                        emit('ai_full_response_done', {'prompt':prompt,'final_text':"Image of " + prompt + " generated."}) 
                        return
                    if task == "model":
                        with open(image_path, 'rb') as img_file:
                            files = {'image': (os.path.basename(image_path), img_file, 'image/png')}
                            response = requests.post(f"{TRELLIS_API_URL}/jobs", files=files)

                        response.raise_for_status()
                        job_info = response.json()
                        job_id = job_info.get("job_id")
                        
                        while True:
                            response = requests.get(f"{TRELLIS_API_URL}/jobs/{job_id}/status").json()
                            if response['status'] == 'complete':
                                response = requests.get(f"{TRELLIS_API_URL}/jobs/{job_id}/result")
                                response.raise_for_status()

                                # Save the image to the static folder with a unique name
                                model_filename = f"{uu}.glb"
                                model_path = os.path.join("static", model_filename)
                                with open(model_path, 'wb') as f:
                                    f.write(response.content)
                                model_url = url_for('static', filename=model_filename)
                                emit('model_response',{'prompt':prompt,"model_url": model_url})
                                emit('ai_full_response_done', {'prompt':prompt,'final_text':"Model of " + prompt + " generated."}) 
                                print(model_url)
                                return
                            else:
                                emit('ai_partial_response', {'text':'Model generating, part 2: ' + response['status'] + '\n','chunk_index':0}) 
                                print('model_generating')
                                time.sleep(1)

                        print(job_info)
                        return
                if task == "image":
                    emit('ai_partial_response', {'text':'Image generating: ' + response['status'] + '\n','chunk_index':0}) 
                if task == "model":
                    emit('ai_partial_response', {'text':'Model generating part 1: ' + response['status'] + '\n','chunk_index':0}) 
                print('image_generating')
                time.sleep(1)

        except Exception as e:
            print(e)
            emit('error_response', {'error': 'System issue, generation'})

    else:
        pass
if __name__ == '__main__':
    templates_dir = os.path.join(os.path.dirname(__file__), 'templates')
    if not os.path.exists(templates_dir):
        os.makedirs(templates_dir)
        logger.info(f"Created 'templates' folder. Ensure your HTML file (e.g., 'index_ws.html') is inside it.")
    
    logger.info(f"Starting Flask-SocketIO server on http://{FLASK_HOST}:{FLASK_PORT}")
    logger.info(f"Ollama Model: {OLLAMA_MODEL}")
    logger.info(f"System Prompt: \"{SYSTEM_PROMPT}\"")
    socketio.run(app, host=FLASK_HOST, allow_unsafe_werkzeug=True, port=FLASK_PORT, debug=True, use_reloader=False if os.environ.get("WERKZEUG_RUN_MAIN") == "true" else True)
