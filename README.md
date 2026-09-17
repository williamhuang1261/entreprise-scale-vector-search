# Vector search at an enterprise scale

This project explores the different techniques used to optimize vector search for extra large datasets.

## Problem

### Why even focus on searches

Search efficiency can be the difference between success and failure. If a user doesn't find what they wanted to shop for with the search, they might go to a competitor. If a developer doesn't find the right documentation for a project, they might need to reinvent the wheel. Unless you are trying to hide something, having an efficient search system in applications is a positive.

Some examples of positive impacts are:

- Computational: Less time needed to perform searches
- Financial: Less usage of the search engines
- Environmental: Less energy needed for searches
- Efficient usage of AI: Makes RAG, multimodal search, fraud detection and other applications better 

### What are some types of search

To solve this problem, different search methods are used, including vector search and keyword search.

Keyword search consists of mapping the content as a set of keywords. During the search, the query will be matched to the keywords, which will then return the content. The problem with keyword search is that it doesn't take semantics into consideration. If the user typed `veggies`, it won't return any content containing the word `vegetables` even though it means the same thing.

Vector search consists of mapping content as vectors (which becomes the key) using a language model. Then, during the search, the query will be represented as a vector as well, and the system will find the most similar content vector(s). Since this search method doesn't rely on the letters themselves, the user will be able to obtain results about `vegetables` when typing `veggies`.

### What is the large scale problem

As the size of datasets increases, vector search can start running into the following bottlenecks:

- A bigger dataset, means a bigger index. Since we are storing vectors as the keys, which are expensive, it can rapidly fill up any memory and/or storage
- It is unfeasible to look to compare every store vector against the stored vector (O(n))
- The use of indexes can accelerate searching, but it becomes computationally expensive to build as size increases
- What if the dataset is too big to fit on a single machine? Then we need a distributed system, thus adding complexity

## Why is it interesting to explore

Datasets will only continue to increase in size, yet searches may still be about information that was created at the beginning of the dataset. This means that the search systems must remain accurate and fast across the entire, ever-growing history of content. Thus, we must be aware of techniques that work well with millions, billions and maybe even trillions of vectors.

## How will this be explored

There are so many things to explore so a clear structure will be needed for this project

### Modularity

This project will be usable through a CLI application. Also, since there are so many things to explore, the architecture will need to be extremely modular. The layers are still to be determined

### Paths

There will 2 distinct paths to explore:

#### Vector search on 1 machine

This will allow the exploration of techniques to reduce computational cost of vector search

#### Vector search on multiple machines

This will allow the exploration of techniques to increase computational capacity efficiently for vector search.

## Project structure 

TO BE DETERMINED
