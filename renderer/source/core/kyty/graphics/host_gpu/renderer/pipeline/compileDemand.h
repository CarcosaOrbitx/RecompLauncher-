#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>

namespace Libs::Graphics::CompileDemand {

// Called with the program lock held. The worker pops under this same queue
// mutex and releases it before publishing under the program lock.
template<class Queue, class Key>
constexpr bool WithdrawLocked(Queue& queue, bool stopping, const Key& key) {
	// Both the search and a middle erase run with two locks held.
	if (stopping || queue.size() > 256) return false;
	const auto it = std::find_if(queue.begin(), queue.end(), [&](const auto& job) {
		return !job->table && !job->guest_traversal && job->key == key;
	});
	if (it == queue.end()) return false;
	queue.erase(it);
	return true;
}

template<class Queue, class Key>
bool Withdraw(std::mutex& mutex, Queue& queue, const bool& stopping, const Key& key) {
	std::lock_guard lock(mutex);
	return WithdrawLocked(queue, stopping, key);
}

struct Job {
	const char* origin{};
	uint32_t cursor{};
	uint32_t built_push_start{};
	bool spec_known{};
	uint64_t spec{}, queued{}, module{}, built_spec{};
	std::atomic<uint64_t> running{}, completing{};
	uint64_t retired{}; // published while holding the program lock
	const char* result = "pending";
};

// m_in_flight carries the slot while the program key is reserved. Both the
// worker and any traced waiter keep a strong reference. Slot zero is untracked.
class Jobs {
public:
	uint32_t Register(std::shared_ptr<Job>& job) {
		std::lock_guard lock(mutex);
		for (size_t i = 0; i < slots.size(); ++i) {
			const auto index = next++ % slots.size();
			if (slots[index].expired()) {
				job = std::make_shared<Job>();
				slots[index] = job;
				return static_cast<uint32_t>(index + 1);
			}
		}
		return 0;
	}
	std::shared_ptr<Job> Get(uint32_t slot) {
		if (!slot) return {};
		std::lock_guard lock(mutex);
		return slots[slot - 1].lock();
	}
private:
	std::mutex mutex;
	size_t next{};
	std::array<std::weak_ptr<Job>, 512> slots{};
};

}

// Saros-Recomp modified this file for the November 30, 2026 Windows performance profiles.
