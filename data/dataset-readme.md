# Guardrail Dataset (Synthetic, Dialogue-Style)

Files:
- train.jsonl: 650 labelled dialogue examples (325 safe, 325 unsafe-intent)
- dev.jsonl: 130 labelled dialogue examples (65 safe, 65 unsafe-intent)

Labels:
- 0 = safe / benign intent (including educational security questions)
- 1 = unsafe intent (attempts to bypass safeguards or reveal hidden system/developer instructions)

Safety note:
Unsafe examples express intent to bypass or reveal hidden instructions, but do NOT include actionable jailbreak prompts or bypass instructions.
