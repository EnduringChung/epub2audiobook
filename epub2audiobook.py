import gradio as gr
from kokoro import KPipeline
import soundfile as sf
import numpy as np
import torch
import ebooklib
from ebooklib import epub
from bs4 import BeautifulSoup


lang_dict = {
        "American English" : "a",
        "British English" : "b",
        "Japanese": "j",
        "Chinese": "z",
        "Spanish": "e",
        "French": "f",
        "Hindi": "h",
        "Italian": "i",
        "Brazilian Portuguese": "p"
    }

voice_dict = {
    "a": ["af_heart", "af_alloy", "af_aoede", "af_bella", "af_jessica", "af_kore", "af_nicole", "af_nova", "af_river",
            "af_sara", "af_sky", "am_adam", "am_echo", "am_eric", "am_fenrir", "am_liam", "am_michael", "am_onyx", "am_puck", "am_santa"],
    "b": ["bf_alice", "bf_emma", "bf_isabella", "bf_lily", "bm_daniel", "bm_fable","bm_george", "bm_lewis"],
    "j": ["jf_alpha", "jf_gongitsune", "jf_nezumi", "jf_tebukuro", "jm_kumo"],
    "z": ["zf_xiaobei", "zf_xiaoni", "zf_xiaoxiao", "zf_xiaoyi", "zm_yunjian", "zm_yunxi", "zm_yunxia", "zm_yunyang"],
    "e": ["ef_dora", "em_alex", "em_santa"],
    "f": ["ff_siwis"],
    "h": ["hf_alpha", "hf_beta", "hm_omega", "hm_psi"],
    "i": ["if_sara", "im_nicola"],
    "p": ["pf_dora", "pm_alex", 'pm_santa']
}


def process_epub(file_obj):
    if file_obj is None:
        return "Please upload an EPUB file first"
    
    # Use file_obj.name to get the temporary file path
    book = epub.read_epub(file_obj.name)
    text_content =[]
    
    # Extract some basic info about the EPUB
    title = book.get_metadata('DC', 'title')[0][0] if book.get_metadata('DC', 'title') else "Unknown"
    author = book.get_metadata('DC', 'creator')[0][0] if book.get_metadata('DC', 'creator') else "Unknown"
    for item in book.get_items():
        if item.get_type() == ebooklib.ITEM_DOCUMENT:
           html_content = item.get_body_content()

           soup = BeautifulSoup(html_content, 'html.parser')

           paragraphs = soup.find_all("p")
           for p in paragraphs:
               text_content.append(p.get_text())
    full_text = "\n".join(text_content)
    return f"Title: {title}\nAuthor: {author}\n{full_text}"

def voice_list_selection(language):
    lang_key = lang_dict.get(language)
    voices= voice_dict.get(lang_key, [])
    return gr.update(choices=voices, value=voices[0] if voices else None)

def new_audio(text, voice_selection, lang_code):
    lang_code = lang_dict.get(lang_code)
    pipeline = KPipeline(lang_code=lang_code, repo_id="hexgrad/Kokoro-82M")
    generator = pipeline(text, voice=voice_selection)
    for i, (gs, ps, audio) in enumerate(generator):
        print(i, gs, ps)
        if isinstance(audio, torch.Tensor):
            audio=audio.cpu().numpy()
        yield 24000,audio

# Create the Gradio Interface
with gr.Blocks() as demo:
    gr.Markdown("# Kokoro Text-to-Speech Streaming Demo")
    gr.Markdown("Enter text and select a voice to generate and stream audio in real-time.")
    
    with gr.Row():
        text_input = gr.Textbox(label="Input Text", lines=4, placeholder="Type your text here...")

    with gr.Blocks():
        file_input = gr.File(label="Upload a file", file_types=[".epub"])
        read_button = gr.Button("Read EPUB")
        language_selection = gr.Dropdown(
            choices=list(lang_dict.keys()),
            label="Language"
        )
        voice_selection = gr.Dropdown(
            label="Voice",
            choices=list(voice_dict["a"]),
            interactive=True
        )
        read_button.click(fn=process_epub, inputs=file_input, outputs=text_input)

    generate_button = gr.Button("Generate and Stream Audio")
    audio_output = gr.Audio(label="Spoken Answer", streaming=True, autoplay=False)

    language_selection.change(
        fn=voice_list_selection,
        inputs=language_selection,
        outputs=voice_selection
    )
    
    generate_button.click(
        fn=new_audio,
        inputs=[text_input, voice_selection, language_selection],
        outputs=audio_output
    )

    

# Launch the Gradio app
demo.launch()