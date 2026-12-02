Correct the guidance on the JAX compilation cache: it is not safe to share between users, since JAX loads compiled programs from it; use one directory per user.
