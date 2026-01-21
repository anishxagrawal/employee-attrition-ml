"""
list_gemini_models.py

Lists available Gemini models from the Generative Language API.
Useful for debugging and checking which models are available.
"""

import os
import json
import urllib.request
import urllib.error
from dotenv import load_dotenv


def list_gemini_models():
    """List available Gemini models from the API."""
    load_dotenv()
    
    api_key = os.environ.get('GEMINI_API_KEY', '')
    
    if not api_key:
        print("ERROR: GEMINI_API_KEY not found in environment")
        return
    
    print(f"GEMINI_API_KEY loaded: {api_key[:6]}...{api_key[-4:]}")
    print()
    
    url = f"https://generativelanguage.googleapis.com/v1beta/models?key={api_key}"
    
    print(f"Fetching models from: https://generativelanguage.googleapis.com/v1beta/models")
    print()
    
    try:
        with urllib.request.urlopen(url, timeout=10) as response:
            response_data = response.read().decode('utf-8')
            response_json = json.loads(response_data)
            
            print(f"Status: {response.status}")
            print(f"Response keys: {list(response_json.keys())}")
            print()
            
            if 'models' in response_json:
                models = response_json['models']
                print(f"Found {len(models)} models:\n")
                
                for model in models:
                    name = model.get('name', 'UNKNOWN')
                    display_name = model.get('displayName', name)
                    methods = model.get('supportedGenerationMethods', [])
                    
                    print(f"  Model: {name}")
                    print(f"    Display: {display_name}")
                    print(f"    Methods: {', '.join(methods)}")
                    print()
            else:
                print("No 'models' key in response")
                print(json.dumps(response_json, indent=2))
    
    except urllib.error.HTTPError as e:
        body = ""
        try:
            body = e.read().decode("utf-8", errors="ignore") if hasattr(e, "read") else ""
        except Exception:
            pass
        
        print(f"HTTPError {e.code} {e.reason}")
        if body:
            print(f"Response body: {body[:1000]}")
    
    except urllib.error.URLError as e:
        print(f"URLError: {e}")
    
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    list_gemini_models()
