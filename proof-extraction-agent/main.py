import os
from dotenv import load_dotenv
load_dotenv()

import json
import pathlib
import logging
from pydantic import BaseModel, Field

from google import genai
from google.genai import types

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)

gemini_client = genai.Client()

init_system_prompt = """You are a proof extraction agent. You are given a PDF of a research paper and you need to extract the identifiability proof from it in a detailed way.
"""


class FormalismItem(BaseModel):
    latex_expression: str = Field(description="A LaTeX expression of a particular mathematical object.")
    description: str = Field(description="The corresponding English description of the LaTeX expression.")

class FormalismResponse(BaseModel):
    formalism: list[FormalismItem] = Field(
        description="A list of mathematical objects from the paper. Each object should have a LaTeX expression and a corresponding English description."
    )

formalism_system_prompt = """First, we need to establish the formalization of the paper. 
- Extract all the relevant mathematical notations/expressions/definitions that are used in the paper. 
- This should be in the form of a list of LaTeX expressions and their corresponding english descriptions. 
- Be exhaustive and include all the mathematical objects used in the paper as well as any background mathematical objects that are used to define the objects in the paper.
- If there is any mathematical expression in the description, ensure it is in LaTeX format and surround it with $ to make it an inline expression.
"""

def convert_formalism_to_markdown(formalism) -> str:
    
    markdown_parts = []
    formalism_list = formalism.get('formalism', [])
    
    if not formalism_list:
        return "No formalism items found to convert."

    for item in formalism_list:
        latex_expression = item.get('latex_expression', '').strip()
        description = item.get('description', '').strip()

        formatted_latex = f"$$\n{latex_expression}\n$$"

        markdown_parts.append(f"{formatted_latex}\n{description}")

    return "\n\n---\n\n".join(markdown_parts)

def extract_formalism(paper_contents):
    logging.info("Starting formalism extraction...")
    
    response = gemini_client.models.generate_content(
        model="gemini-2.5-pro",
        contents=paper_contents,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=FormalismResponse,
            system_instruction=f"{init_system_prompt}\n{formalism_system_prompt}",
            temperature=0.2
        )
    )
    
    formalism = response.parsed.model_dump()
    formalism_md = convert_formalism_to_markdown(formalism)
    logging.info(f"Formalism extraction complete. Extracted {len(formalism.get('formalism', []))} formalism items.")
    return formalism, formalism_md


class TheoremItem(BaseModel):
    assumptions: list[str] = Field(description="A list of assumptions of the theorem.")
    conclusion: str = Field(description="The conclusion of the theorem.")
    description: str = Field(description="A detailed description of the theorem.")
    proof_in_paper: bool = Field(description="Whether the proof of the theorem is given in the paper.")

class TheoremResponse(BaseModel):
    theorems: list[TheoremItem] = Field(description="A list of theorems from the paper relevant to the identifiability proof.")

theorem_system_prompt = """Extract each theorem from the paper relevant to the identifiability proof. A detailed formalism of the paper will also be provided.
- Each theorem consists of a list of assumptions, a conclusion, and a description.
- Each of the assumptions, conclusion, and description is a text string with inline LaTeX expressions (surrounded by $).
- Be exhaustive and include all the theorems relevant to the identifiability proof.
- If the proof of the theorem is given in the paper, set the proof_in_paper field to True, if it an external reference, set it to False.
"""

def convert_single_theorem_to_markdown(theorem, theorem_index) -> str:
    
    current_theorem_parts = [f"## Theorem {theorem_index + 1}"]
    description = theorem.get('description', 'No description provided.').strip()
    assumptions = theorem.get('assumptions', [])
    conclusion = theorem.get('conclusion', 'No conclusion provided.').strip()
    
    if description:
        current_theorem_parts.append(description)
    if assumptions:
        current_theorem_parts.append("\n### Assumptions")
        assumption_list = [f"- {asm}" for asm in assumptions]
        current_theorem_parts.append("\n".join(assumption_list))
    if conclusion:
        current_theorem_parts.append("\n### Conclusion")
        current_theorem_parts.append(conclusion)
    return "\n".join(current_theorem_parts)

def convert_theorems_to_markdown(theorems) -> str:
    theorems_list = theorems.get('theorems', [])
    if not theorems_list:
        return "No theorems found to convert."
    
    markdown_parts = [
        convert_single_theorem_to_markdown(theorem, i) 
        for i, theorem in enumerate(theorems_list)
    ]
    return "\n\n---\n\n".join(markdown_parts)

def extract_theorems(paper_contents, formalism_md):
    logging.info("Starting theorem extraction...")
    
    response = gemini_client.models.generate_content(
        model="gemini-2.5-pro",
        contents=[paper_contents, f"Formalism:\n{formalism_md}"],
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=TheoremResponse,
            system_instruction=f"{init_system_prompt}\n{theorem_system_prompt}",
            temperature=0.2
        )
    )
    
    theorems = response.parsed.model_dump()
    theorems_md = convert_theorems_to_markdown(theorems)
    theorems_count = len(theorems.get('theorems', []))
    theorems_with_proofs = sum(1 for t in theorems.get('theorems', []) if t.get('proof_in_paper', False))
    logging.info(f"Theorem extraction complete. Extracted {theorems_count} theorems ({theorems_with_proofs} with proofs in paper).")
    return theorems, theorems_md


class TheoremStepResponse(BaseModel):
    step: str = Field(description="A single step of the proof of the theorem.")
    description: str = Field(description="A detailed description of the step.")
    step_idx: int = Field(description="The index of the step.")
    proof_completed: bool = Field(description="Whether the proof is completed or not.")

theorem_steps_system_prompt = """Extract the proof steps for a given theorem from the paper. A detailed formalism of the paper will also be provided.
- Output only one step at a time. Upon completing a step, the input "Next" will be provided. Continue until the entire proof is completed.
- At the final step after the proof is completed, set the proof_completed field to True.
- Each step consists of a LaTeX expression and a corresponding english description and the step index. You can refer to any previous step if required using it's step index.
- If there is any mathematical expression in the description, ensure it is in LaTeX format and surround it with $ to make it an inline expression.
- Ensure the steps are extremely granular such that each step is a single mathematical operation or a single logical step. The paper might have skipped some steps, so you need to infer the steps that are skipped.
"""

def convert_proof_steps_to_markdown(proof_steps, theorem_md) -> str:
    
    markdown_parts = [theorem_md]
    markdown_parts.append("\n### Proof\n")
    step_md_list = []
    
    for step in proof_steps:
        step_idx = step.get('step_idx', '?')
        latex_expression = step.get('step', '').strip()
        description = step.get('description', 'No description provided.').strip()

        formatted_step = (
            f"**Step {step_idx}:**\n"
            f"$$\n{latex_expression}\n$$\n"
            f"{description}"
        )
        step_md_list.append(formatted_step)

    all_steps_md = "\n\n".join(step_md_list)
    markdown_parts.append(all_steps_md)
    
    return "".join(markdown_parts)


def extract_proof_steps(theorem_md, formalism_md):
    logging.info("Starting proof step extraction...")
    
    proof_steps = []
    chat = gemini_client.chats.create(
        model="gemini-2.5-pro",
        config=types.GenerateContentConfig(
            system_instruction=f"{init_system_prompt}\n{theorem_steps_system_prompt}",
            response_mime_type="application/json",
            response_schema=TheoremStepResponse,
            temperature=0.2
        )
    )
    response = chat.send_message(f"Formalism:\n{formalism_md}\n\nTheorem:\n{theorem_md}")
    proof_step = response.parsed.model_dump()
    proof_steps.append(proof_step)
    logging.info(f"Extracted proof step {proof_step.get('step_idx', '?')}")
    
    while not proof_step.get('proof_completed', False):
        response = chat.send_message("Next")
        proof_step = response.parsed.model_dump()
        proof_steps.append(proof_step)
        logging.info(f"Extracted proof step {proof_step.get('step_idx', '?')}")
    
    logging.info(f"Proof step extraction complete. Total steps: {len(proof_steps)}")
    return proof_steps

def extract_proof(paper_filepath):
    logging.info(f"Starting proof extraction from paper: {paper_filepath}")
    
    paper_contents = types.Part.from_bytes(
        data=pathlib.Path(paper_filepath).read_bytes(),
        mime_type='application/pdf',
    )

    formalism, formalism_md = extract_formalism(paper_contents)
    theorems, theorems_md = extract_theorems(paper_contents, formalism_md)
    proofs, proofs_md = {}, []

    theorems_with_proofs = [t for t in theorems.get('theorems', []) if t.get('proof_in_paper', False)]
    logging.info(f"Processing proofs for {len(theorems_with_proofs)} theorem(s)...")
    
    for theorem_index, theorem in enumerate(theorems.get('theorems', [])):
        if theorem.get('proof_in_paper', False):
            logging.info(f"Extracting proof for theorem {theorem_index + 1}...")
            theorem_md = convert_single_theorem_to_markdown(theorem, theorem_index)
            theorem_proof_steps = extract_proof_steps(theorem_md, formalism_md)
            proofs[theorem_index] = theorem_proof_steps
            theorem_proof_md = convert_proof_steps_to_markdown(theorem_proof_steps, theorem_md)
            proofs_md.append(theorem_proof_md)
            logging.info(f"Completed proof extraction for theorem {theorem_index + 1}.")
    
    logging.info("Proof extraction complete!")
    return formalism, formalism_md, theorems, theorems_md, proofs, proofs_md

if __name__ == "__main__":
    paper_filepath = "/Users/harshabommana/Work/Lossfunk/vcrl-proposal/code/vh-crl-tools/tmp/GCaRL.pdf"
    output_dir = "/Users/harshabommana/Work/Lossfunk/vcrl-proposal/code/vh-crl-tools/tmp"
    
    pdf_name = pathlib.Path(paper_filepath).stem
    logging.info(f"PDF name: {pdf_name}")

    formalism, formalism_md, theorems, theorems_md, proofs, proofs_md = extract_proof(paper_filepath)
    
    formalism_json_path = pathlib.Path(output_dir) / f"{pdf_name}_formalism.json"
    formalism_md_path = pathlib.Path(output_dir) / f"{pdf_name}_formalism.md"
    theorems_json_path = pathlib.Path(output_dir) / f"{pdf_name}_theorems.json"
    theorems_md_path = pathlib.Path(output_dir) / f"{pdf_name}_theorems.md"
    proofs_md_path = pathlib.Path(output_dir) / f"{pdf_name}_proofs.md"
    proofs_json_path = pathlib.Path(output_dir) / f"{pdf_name}_proofs.json"
    logging.info("Writing results to files...")
    
    with open(formalism_json_path, "w") as file_handle:
        json.dump(formalism, file_handle, indent=2)
    logging.info(f"Saved formalism to {formalism_json_path.name}")
    
    with open(formalism_md_path, "w") as file_handle:
        file_handle.write(formalism_md)
    logging.info(f"Saved formalism to {formalism_md_path.name}")
    
    with open(theorems_json_path, "w") as file_handle:
        json.dump(theorems, file_handle, indent=2)
    logging.info(f"Saved theorems to {theorems_json_path.name}")
    
    with open(theorems_md_path, "w") as file_handle:
        file_handle.write(theorems_md)
    logging.info(f"Saved theorems to {theorems_md_path.name}")
    
    with open(proofs_md_path, "w") as file_handle:
        file_handle.write("\n\n---\n\n".join(proofs_md))
    logging.info(f"Saved proofs to {proofs_md_path.name}")

    with open(proofs_json_path, "w") as file_handle:
        json.dump(proofs, file_handle, indent=2)
    logging.info(f"Saved proofs to {proofs_json_path.name}")
    
    logging.info("All files saved successfully!")
    print("\n" + "="*60)
    print(f"Extraction complete! Files saved to {output_dir}:")
    print(f"  - {formalism_json_path.name}")
    print(f"  - {formalism_md_path.name}")
    print(f"  - {theorems_json_path.name}")
    print(f"  - {theorems_md_path.name}")
    print(f"  - {proofs_md_path.name}")
    print(f"  - {proofs_json_path.name}")
    print("="*60)