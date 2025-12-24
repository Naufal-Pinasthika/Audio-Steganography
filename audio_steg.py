import numpy as np
import scipy.io.wavfile
import sys

SEGMENT_SIZE = 4096
START_INDEX = 200
MARKER_START = "@@@"
MARKER_END = "###"

def text_to_bits(text):
    bits = []
    for char in text:
        binary_string = format(ord(char), '08b')
        for bit in binary_string:
            bits.append(int(bit))
    return bits

def bits_to_text(bits_string):
    chars = []
    for i in range(0, len(bits_string), 8):
        byte = bits_string[i:i+8]
        if len(byte) == 8:
            chars.append(chr(int(byte, 2)))
    return "".join(chars)

def load_audio(filename):
    rate, data = scipy.io.wavfile.read(filename)
    channels = data.copy()
    
    num_segments = int(np.ceil(len(data) / SEGMENT_SIZE))
    padded_size = num_segments * SEGMENT_SIZE
    
    if len(channels.shape) == 1:
        channels.resize(padded_size, refcheck=False)
        channels = channels[np.newaxis]
    else:
        channels.resize((padded_size, channels.shape[1]), refcheck=False)
        channels = channels.T
        
    return rate, channels

def save_audio(filename, rate, channels):
    scipy.io.wavfile.write(filename, rate, channels.T)

def encode_process(filename):
    rate, channels = load_audio(filename)
    
    message = input("Enter message: ") 
    full_message = MARKER_START + message + MARKER_END
    binary_message = text_to_bits(full_message)
    
    msg_length = len(binary_message)
    max_capacity = (SEGMENT_SIZE // 2) - START_INDEX
    
    if msg_length > max_capacity:
        print("Message too long.")
        return

    segment = channels[0][:SEGMENT_SIZE]
    
    spectrum = np.fft.fft(segment)
    magnitude = np.abs(spectrum)
    phase = np.angle(spectrum)
    
    for i in range(msg_length):
        bit = binary_message[i]
        freq_idx = START_INDEX + i
        mirror_idx = SEGMENT_SIZE - freq_idx
        
        target_angle = np.pi/2 if bit == 0 else -np.pi/2
        
        phase[freq_idx] = target_angle
        phase[mirror_idx] = -target_angle
        
        if magnitude[freq_idx] < 500:
            magnitude[freq_idx] = 500
        if magnitude[mirror_idx] < 500:
            magnitude[mirror_idx] = 500
            
    new_spectrum = magnitude * np.exp(1j * phase)
    new_segment = np.fft.ifft(new_spectrum).real
    
    channels[0][:SEGMENT_SIZE] = new_segment.astype(np.int16)
    
    output_name = "steg_" + filename
    save_audio(output_name, rate, channels)
    print(f"Saved to {output_name}")

def decode_process(filename):
    rate, channels = load_audio(filename)
    
    segment = channels[0][:SEGMENT_SIZE]
    
    spectrum = np.fft.fft(segment)
    phase = np.angle(spectrum)

    extracted_bits = ""
    for i in range(2000):
        freq_idx = START_INDEX + i
        angle = phase[freq_idx]
        
        if angle > 0:
            extracted_bits += "0"
        else:
            extracted_bits += "1"

    raw_text = bits_to_text(extracted_bits)
    
    if MARKER_START in raw_text and MARKER_END in raw_text:
        content = raw_text.split(MARKER_START)[1]
        clean_message = content.split(MARKER_END)[0]
        print(f"Message: {clean_message}")
    else:
        print("No hidden message found.")

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python test.py <file> <encode/decode>")
    elif sys.argv[2] == "encode":
        encode_process(sys.argv[1])
    elif sys.argv[2] == "decode":
        decode_process(sys.argv[1])