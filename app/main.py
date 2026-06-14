import argparse
import os
import sys
import json
import subprocess  # Added to execute shell commands
from openai import OpenAI

API_KEY = os.getenv("OPENROUTER_API_KEY")
BASE_URL = os.getenv("OPENROUTER_BASE_URL", default="https://openrouter.ai/api/v1")

# Define Read, Write, and Bash tools so the model knows its full capabilities
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "Read",
            "description": "Read and return the contents of a file",
            "parameters": {
                "type": "object",
                "properties": {
                    "file_path": {
                        "type": "string",
                        "description": "The path to the file to read"
                    }
                },
                "required": ["file_path"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "Write",
            "description": "Write content to a file",
            "parameters": {
                "type": "object",
                "required": ["file_path", "content"],
                "properties": {
                    "file_path": {
                        "type": "string",
                        "description": "The path of the file to write to"
                    },
                    "content": {
                        "type": "string",
                        "description": "The content to write to the file"
                    }
                }
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "Bash",
            "description": "Execute a shell command",
            "parameters": {
                "type": "object",
                "required": ["command"],
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "The command to execute"
                    }
                }
            }
        }
    }
]

def main():
    p = argparse.ArgumentParser()
    p.add_argument("-p", required=True)
    args = p.parse_args()

    if not API_KEY:
        raise RuntimeError("OPENROUTER_API_KEY is not set")

    client = OpenAI(api_key=API_KEY, base_url=BASE_URL)

    # 1. Initialize the messages list before the loop to maintain conversation history
    messages = [{"role": "user", "content": args.p}]

    # 2. Start the Agent Loop
    while True:
        chat = client.chat.completions.create(
            model="anthropic/claude-haiku-4.5",
            messages=messages,
            tools=TOOLS
        )

        if not chat.choices or len(chat.choices) == 0:
            raise RuntimeError("no choices in response")

        message = chat.choices[0].message

        # 3. Append the assistant's response to the message history
        messages.append(message)

        # 4. Check if the model requested any tool calls
        if message.tool_calls:
            for tool_call in message.tool_calls:
                if tool_call.function.name == "Read":
                    arguments = json.loads(tool_call.function.arguments)
                    file_path = arguments.get("file_path")
                    
                    try:
                        with open(file_path, 'r') as file:
                            content = file.read()
                    except Exception as e:
                        content = f"Error reading file: {e}"
                    
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": content
                    })
                    
                elif tool_call.function.name == "Write":
                    arguments = json.loads(tool_call.function.arguments)
                    file_path = arguments.get("file_path")
                    file_content = arguments.get("content")
                    
                    try:
                        with open(file_path, 'w') as file:
                            file.write(file_content)
                        tool_response = "File written successfully."
                    except Exception as e:
                        tool_response = f"Error writing file: {e}"
                    
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": tool_response
                    })

                elif tool_call.function.name == "Bash":
                    arguments = json.loads(tool_call.function.arguments)
                    command = arguments.get("command")
                    
                    # Execute the shell command and capture stdout/stderr
                    try:
                        result = subprocess.run(
                            command,
                            shell=True,
                            capture_output=True,
                            text=True
                        )
                        # Combine standard output and error output for the model
                        tool_response = result.stdout + result.stderr
                    except Exception as e:
                        tool_response = f"Error executing bash command: {e}"
                    
                    # Append the bash execution result back to the messages loop
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": tool_response
                    })
        else:
            # 5. If no tool calls, the model has reached the final answer
            if message.content:
                print(message.content, end="")
            
            # Exit the loop and terminate the program
            break

if __name__ == "__main__":
    main()