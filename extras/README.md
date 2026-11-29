# extras/

`lr-puzzle.json` holds one matrix with nonnegative entries and determinant 1, and the SHA-256 of a 16-character
phrase. The matrix encodes the phrase. If you recover it, the hash tells you so, and the phrase opens `note.enc`:

    openssl enc -d -aes-256-cbc -pbkdf2 -iter 600000 -in note.enc -pass pass:'PHRASE'

This is a toy: `openssl enc` in CBC mode does not authenticate its data, and nothing here is meant as security.
Nothing in the note's proofs, statements or constants depends on this folder.

If you solved it and want your name listed below, write to tdnguyen.research@gmail.com with a subject that starts
with [af591f35]. Replies are not promised. An error in the note itself is worth far more than the puzzle: please
report one if you find it.

Solved by: (nobody yet)
