# Distributed systems notes

Raft is a consensus algorithm that elects a leader and replicates a log across a cluster. A log entry is committed after it is stored on a majority quorum of voting members. Raft uses terms to distinguish leadership epochs; a server that observes a higher term steps down. Followers grant a vote for at most one candidate in a term, subject to the candidate having an up-to-date log.

Leader election uses randomized election timeouts to reduce repeated split votes. A candidate requests votes, and a majority quorum is needed to become leader. Heartbeats are empty AppendEntries messages that tell followers the leader is still active. If a follower's election timeout expires without a valid heartbeat, it may start an election.

Replication and commitment are distinct. A leader sends log entries to followers and advances its commit index when the entry is replicated on a majority, while respecting Raft's current-term commitment rule. A network partition can prevent one side from reaching a quorum; the minority side cannot safely commit new entries. Consensus favors consistency over availability for writes that cannot obtain a majority.
