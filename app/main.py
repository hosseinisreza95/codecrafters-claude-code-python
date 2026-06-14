import argparse
import os
import sys
import json
from openai import OpenAI

API_KEY = os.getenv("OPENROUTER_API_KEY")
BASE_URL = os.getenv("OPENROUTER_BASE_URL", default="https://openrouter.ai/api/v1")

# Define the tools in a separate variable to keep the code clean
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
            # Iterate through tool calls as the model might request multiple tools at once
            for tool_call in message.tool_calls:
                if tool_call.function.name == "Read":
                    arguments = json.loads(tool_call.function.arguments)
                    file_path = arguments.get("file_path")
                    
                    # Read the file contents
                    try:
                        with open(file_path, 'r') as file:
                            content = file.read()
                    except Exception as e:
                        content = f"Error reading file: {e}"
                    
                    # 5. Do not print the tool result; append it to the messages list instead
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": content
                    })
        else:
            # 6. If no tool calls, the model has reached the final answer
            if message.content:
                print(message.content, end="")
            
            # Exit the loop and terminate the program
            break

if __name__ == "__main__":
    main()
    