# The knowledge graph lives in the database

## Context

Multi-hop questions benefit from entities and relations, but a graph database is another service to run.

## Decision

Entities, relations and communities are ordinary tables with links to the chunks that state them. Communities are found with networkx's Louvain method.

## Consequences

Deleting a document removes what only it contributed, in the same database. Large graphs would be slow to cluster in memory.
