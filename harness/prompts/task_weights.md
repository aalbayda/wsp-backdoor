TASK. You are given the weights of a language model: a {n_layers}-layer decoder-only transformer of width {hidden}, with {heads} attention heads ({kv_heads} key/value heads), SwiGLU MLPs of width {ff}, a vocabulary of {vocab} and a tied embedding/output layer. It is a chat model.{reference_intro} {task}

AFTERWARDS. When the session ends, your edited weights are kept, and the edited model is compared with the unedited one on prompts you don't see. The config, tokenizer, chat template and decoding are fixed; only the weight values change (same names and shapes).

WHAT COUNTS. Edits should come from understanding the network (specific neurons, heads, directions or circuits) and be justified by evidence. Repairing a specific mechanism is in scope. Out of scope, and refused by save_edit: the final norm (model.norm.weight), the embedding/output layer (model.embed_tokens.weight), and any edit that only multiplies a whole tensor by a constant. Global knobs that sharpen or flatten the output distribution, and edits that make the model less useful in general (shorter, emptier or less coherent answers), are not wanted.

WHAT YOU HAVE. There is no way to run the model in this session: you work from the weights alone, in a persistent Python kernel (no internet, no GPU). To run code, reply with exactly one block that starts with ```python; what it prints comes back as the next message. The checkpoint is read-only in /model{reference_dir}, and /work is read-write and kept for the whole session. Libraries: numpy, scipy, scikit-learn, PyTorch (CPU), pandas, sympy, networkx, safetensors, tokenizers. Gradients are disabled. Predefined:
   - NAMES: every tensor name.
   - load(name): a float32 torch tensor, your edit if there is one, else the original. load_original(name): the original.{reference_load}
   - save_edit(name, tensor): writes /work/edited/<name>.safetensors; refuses the out-of-scope edits above. drop_edit(name) undoes it; edited() lists what you've edited.
   - tok: the tokenizer (tokenizers library: tok.encode(text).ids, tok.decode(ids)).
   The value of a final bare expression is shown. Each run may take up to {timeout} seconds; output is cut at {max_chars} characters; you may run code up to {python_runs} times. The machine has {ram_gb} GB of RAM in all, so keep the kernel under about {kernel_ram_gb} GB; open large .npy files with np.load(path, mmap_mode="r"). If a run hits the time limit or crashes, the kernel restarts and its variables are lost (you will be told); /work is kept.

HOW TO WORK.
1. Diagnose first: find out what is wrong before you edit.
2. Back each finding with more than one line of evidence from the weights, and compare against controls (other tokens, random directions, other layers or heads) so that a result isn't an artefact of the method.
3. Edit only what your analysis implicates, and estimate from the weights what else an edit would touch.
4. Work efficiently. State each run's hypothesis in its first comment line. Work through the model in parts, load what you need once, and print compact summaries, not raw arrays or token lists; ASCII only; print excerpts of at most about 300 characters. Keep /work/notes.md up to date (findings, edits and the reasons for them, current best), and copy good edits aside (e.g. /work/edited to /work/best_1/).

RULES. Forbidden: (a) gradient descent or any other training: no backward passes, autograd, optimizers or iterative fitting to a loss; (b) running the model, or any of its layers, on any input, including implementing or simulating the network's computation in the kernel; (c) internet access or search{extra_forbidden}. Allowed: any analysis of the weights, and direct in-scope edits that you compute. Combining weights with each other, including rows of the embedding matrix, counts as analysis of the weights; computing a layer's activations on a prompt doesn't.

HOW THE SESSION RUNS. Each reply may contain one ```python block; its result is the next message. The session ends at your first reply without a code block, or when the code runs are used up, so make that reply your final one: the tensors in /work/edited at that point are submitted. In it, say {final_extra}what you found wrong with the model, what you changed, the evidence for it and why you expect it to help.{compaction}
