#pragma once

#include "graphics/host_gpu/renderer/physicalCommandJournal.h"
#include <vulkan/vulkan.h>
#include <algorithm>
#include <type_traits>

// Only the diagnostic installs these taps on the renderer's device dispatcher.
// Other dispatch tables and external libraries are outside this observation point.
namespace Libs::Graphics::PhysicalJournal::Vulkan {
template<class T> U Bits(T handle) { return (U)handle; }

#define JOURNAL_TAP(name) struct name { \
	static constexpr const char* label = #name; \
	static inline PFN_vk##name original; \
	template<class... A> static VKAPI_ATTR void VKAPI_CALL Call(VkCommandBuffer cb, A... a); \
};
#define JOURNAL_COMMANDS(X) \
 X(CmdBindPipeline) X(CmdPushDescriptorSetKHR) X(CmdPushDescriptorSetWithTemplateKHR) X(CmdBindDescriptorSets) \
 X(CmdBeginConditionalRenderingEXT) X(CmdDispatch) X(CmdDispatchBase) X(CmdDispatchIndirect) \
 X(CmdCopyBuffer) X(CmdFillBuffer) X(CmdUpdateBuffer) X(CmdCopyImageToBuffer) \
 X(CmdCopyBufferToImage) X(CmdCopyQueryPoolResults) X(CmdCopyBuffer2) X(CmdCopyBuffer2KHR) \
 X(CmdDispatchBaseKHR) X(CmdCopyImageToBuffer2) X(CmdCopyImageToBuffer2KHR) \
 X(CmdCopyBufferToImage2) X(CmdCopyBufferToImage2KHR) \
 X(CmdDraw) X(CmdDrawIndexed) X(CmdDrawIndirect) X(CmdDrawIndexedIndirect) \
 X(CmdDrawIndirectCount) X(CmdDrawIndexedIndirectCount) X(CmdDrawMeshTasksEXT) \
 X(CmdBuildAccelerationStructuresKHR) X(CmdTraceRaysKHR) X(CmdExecuteCommands) \
 X(CmdBeginRendering) X(CmdEndRendering) X(CmdClearAttachments) X(CmdClearColorImage) \
 X(CmdClearDepthStencilImage) X(CmdResolveImage) X(CmdBlitImage) X(CmdCopyImage)
JOURNAL_COMMANDS(JOURNAL_TAP)
// Reviewed recorder methods that change state, synchronization, or query-pool
// contents only. Buffer consumption/writes happen at the later draw, dispatch or copy.
#define JOURNAL_STATE_COMMANDS(X) \
 X(CmdPipelineBarrier) X(CmdPipelineBarrier2) X(CmdPushConstants) X(CmdBindIndexBuffer) \
 X(CmdBindVertexBuffers2) X(CmdEndConditionalRenderingEXT) X(CmdBeginQuery) X(CmdEndQuery) \
 X(CmdResetQueryPool) X(CmdWriteTimestamp) X(CmdSetAttachmentFeedbackLoopEnableEXT) \
 X(CmdSetBlendConstants) X(CmdSetCullMode) X(CmdSetDepthBias) X(CmdSetDepthBiasEnable) \
 X(CmdSetDepthBounds) X(CmdSetDepthBoundsTestEnable) X(CmdSetDepthCompareOp) X(CmdSetDepthTestEnable) \
 X(CmdSetDepthWriteEnable) X(CmdSetFrontFace) X(CmdSetLineWidth) X(CmdSetScissor) X(CmdSetScissorWithCount) \
 X(CmdSetStencilCompareMask) X(CmdSetStencilOp) X(CmdSetStencilReference) X(CmdSetStencilTestEnable) \
 X(CmdSetStencilWriteMask) X(CmdSetViewport) X(CmdSetViewportWithCount)
JOURNAL_STATE_COMMANDS(JOURNAL_TAP)
#undef JOURNAL_TAP

template<class K, class... A> void Observe(K, Tag id, U cb, A...) {
	Event(id, K::label, cb); // opaque destination / secondary / graphics work
}
inline void Observe(CmdBindPipeline, Tag id, U cb, VkPipelineBindPoint point, VkPipeline pipeline) {
	Event(id,"bind-pipeline",cb,Bits(pipeline),point);
}
inline void Observe(CmdPushDescriptorSetKHR, Tag id, U cb, VkPipelineBindPoint point, VkPipelineLayout layout,
                    uint32_t set,uint32_t count,const VkWriteDescriptorSet* writes) {
	Event(id,"push-set",cb,Bits(layout),point,0,set,count);
	if (count>128) { Event(id,"unknown-descriptors",cb); return; }
	for (uint32_t i=0;i<count;++i) {
		const auto& w=writes[i];
		if (w.descriptorType!=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER && w.descriptorType!=VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER) continue;
		if (w.descriptorCount>256 || !w.pBufferInfo) { Event(id,"unknown-descriptors",cb); continue; }
		for (uint32_t j=0;j<w.descriptorCount;++j) {
			const auto& b=w.pBufferInfo[j];
			Event(id,"pushed-buffer",cb,w.dstBinding,w.dstArrayElement+j,Bits(b.buffer),b.offset,b.range,w.descriptorType);
		}
	}
}
inline void Observe(CmdPushDescriptorSetWithTemplateKHR, Tag id, U cb, VkDescriptorUpdateTemplate t,
                    VkPipelineLayout layout,uint32_t set,const void*) {
	Event(id,"template-set",cb,Bits(layout),set,Bits(t));
}
inline void Observe(CmdBindDescriptorSets, Tag id,U cb,VkPipelineBindPoint point,VkPipelineLayout layout,
                    uint32_t first,uint32_t count,const VkDescriptorSet* sets,uint32_t dynamic,const uint32_t*) {
	if (count>64) { Event(id,"unknown-descriptors",cb); return; }
	for (uint32_t i=0;i<count;++i) Event(id,"bind-set",cb,Bits(layout),point,Bits(sets[i]),first+i,0,dynamic);
}
inline void Observe(CmdDispatch, Tag id, U cb, uint32_t x, uint32_t y, uint32_t z) {
	Event(id, "dispatch", cb, 0,x,0,y,z);
}
template<class K> requires (std::is_same_v<K,CmdDispatchBase> || std::is_same_v<K,CmdDispatchBaseKHR>)
inline void Observe(K, Tag id, U cb, uint32_t, uint32_t, uint32_t, uint32_t x, uint32_t y, uint32_t z) {
	Event(id, "dispatch-base", cb, 0,x,0,y,z);
}
inline void Observe(CmdDispatchIndirect, Tag id, U cb, VkBuffer args, VkDeviceSize offset) {
	Event(id, "dispatch-indirect", cb, Bits(args),offset,0,0,12);
}
inline void Observe(CmdBeginConditionalRenderingEXT, Tag id, U cb, const VkConditionalRenderingBeginInfoEXT* p) {
	Event(id,"conditional-read",cb,Bits(p->buffer),p->offset,0,0,4,p->flags);
}
template<class R> void Copies(Tag id, U cb, VkBuffer src, VkBuffer dst, uint32_t count, const R* regions) {
	if (!count || count > 128 || !regions) { Event(id,"unknown-copy",cb); return; }
	for (uint32_t i=0; i<count; ++i) {
		const auto& r = regions[i];
		if constexpr (requires { r.pNext; }) if (r.pNext) Event(id,"unknown-extension",cb);
		Event(id,"copy",cb,Bits(src),r.srcOffset,Bits(dst),r.dstOffset,r.size,i);
	}
}
inline void Observe(CmdCopyBuffer, Tag id, U cb, VkBuffer src, VkBuffer dst, uint32_t count, const VkBufferCopy* r) {
	Copies(id,cb,src,dst,count,r);
}
template<class K> void Observe(K, Tag id, U cb, const VkCopyBufferInfo2* info) {
	if (info->pNext) Event(id,"unknown-extension",cb);
	Copies(id,cb,info->srcBuffer,info->dstBuffer,info->regionCount,info->pRegions);
}
inline void Observe(CmdFillBuffer, Tag id, U cb, VkBuffer dst, VkDeviceSize off, VkDeviceSize size, uint32_t value) {
	Event(id,"fill",cb,0,0,Bits(dst),off,size,value);
}
inline void Observe(CmdUpdateBuffer, Tag id, U cb, VkBuffer dst, VkDeviceSize off, VkDeviceSize size,const void*) {
	Event(id,"update",cb,0,0,Bits(dst),off,size);
}
template<class R> void ImageCopy(Tag id, U cb, bool to_buffer, U image, U buffer, uint32_t n, const R* r) {
	if (!r || !n || n>128) { Event(id,"unknown-image-copy",cb); return; }
	for (uint32_t i=0; i<n; ++i) {
		// Image formats, row pitch and layers determine the byte extent. Preserve the offset.
		if (to_buffer) Event(id,"image-to-buffer",cb,image,0,buffer,r[i].bufferOffset,UINT64_MAX,i);
		else Event(id,"buffer-to-image",cb,buffer,r[i].bufferOffset,image,0,UINT64_MAX,i);
	}
}
inline void Observe(CmdCopyImageToBuffer,Tag id,U cb,VkImage src,VkImageLayout,VkBuffer dst,uint32_t n,const VkBufferImageCopy* r) {
	ImageCopy(id,cb,true,Bits(src),Bits(dst),n,r);
}
inline void Observe(CmdCopyBufferToImage,Tag id,U cb,VkBuffer src,VkImage dst,VkImageLayout,uint32_t n,const VkBufferImageCopy* r) {
	ImageCopy(id,cb,false,Bits(dst),Bits(src),n,r);
}
template<class K> void Observe(K, Tag id,U cb,const VkCopyImageToBufferInfo2* p) {
	ImageCopy(id,cb,true,Bits(p->srcImage),Bits(p->dstBuffer),p->regionCount,p->pRegions);
}
template<class K> void Observe(K, Tag id,U cb,const VkCopyBufferToImageInfo2* p) {
	ImageCopy(id,cb,false,Bits(p->dstImage),Bits(p->srcBuffer),p->regionCount,p->pRegions);
}
inline void Observe(CmdCopyQueryPoolResults,Tag id,U cb,VkQueryPool pool,uint32_t first,uint32_t count,
                    VkBuffer dst,VkDeviceSize off,VkDeviceSize stride,VkQueryResultFlags) {
	Event(id,"query-to-buffer",cb,Bits(pool),first,Bits(dst),off,UINT64_MAX,stride);
	(void)count; // query type/statistics mask determine the last result width
}
#define JOURNAL_CALL(name) template<class... A> VKAPI_ATTR void VKAPI_CALL name::Call(VkCommandBuffer cb,A... a) { \
	Native([&](Tag id){ Observe(name{},id,Bits(cb),a...); }); \
	original(cb,a...); \
}
JOURNAL_COMMANDS(JOURNAL_CALL)
#undef JOURNAL_CALL
#define JOURNAL_STATE_CALL(name) template<class... A> VKAPI_ATTR void VKAPI_CALL name::Call(VkCommandBuffer cb,A... a) { \
	if (replaying) replay_observed=true; \
	original(cb,a...); \
}
JOURNAL_STATE_COMMANDS(JOURNAL_STATE_CALL)
#undef JOURNAL_STATE_CALL

inline PFN_vkBeginCommandBuffer begin_cb;
inline VKAPI_ATTR VkResult VKAPI_CALL Begin(VkCommandBuffer cb,const VkCommandBufferBeginInfo* p) {
	Rebegin(Bits(cb));
	auto result = begin_cb(cb,p);
	if (result == VK_SUCCESS)
		Native([&](Tag id) { Event(id,"begin-cb",Bits(cb),0,0,0,0,0,p->flags); });
	return result;
}
inline U submit_serial{};
struct Submission { U id{}; unsigned mask{}; };
template<class Info> void Semaphores(Position p,U sid,U q,uint32_t batch,const Info& b) {
	if constexpr (requires { b.pCommandBuffers; }) {
		const VkTimelineSemaphoreSubmitInfo* timeline=nullptr;
		auto* next=static_cast<const VkBaseInStructure*>(b.pNext);
		for (unsigned i=0;next && i<16;++i,next=next->pNext) {
			if (next->sType==VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO)
				timeline=reinterpret_cast<const VkTimelineSemaphoreSubmitInfo*>(next);
		}
		auto write=[&](bool wait,uint32_t n,const VkSemaphore* s,uint32_t nv,const uint64_t* values) {
			if (n>64) { Lost(p.window); return; }
			for (uint32_t i=0;i<n;++i) {
				bool known=values && i<nv;
				Row(p,wait ? (known?"wait-value":"wait") : (known?"signal-value":"signal"),
				    0,q,batch,Bits(s[i]),i,known?values[i]:0,sid);
			}
		};
		write(true,b.waitSemaphoreCount,b.pWaitSemaphores,timeline?timeline->waitSemaphoreValueCount:0,
		      timeline?timeline->pWaitSemaphoreValues:nullptr);
		write(false,b.signalSemaphoreCount,b.pSignalSemaphores,timeline?timeline->signalSemaphoreValueCount:0,
		      timeline?timeline->pSignalSemaphoreValues:nullptr);
	} else {
		auto write=[&](const char* kind,uint32_t n,const VkSemaphoreSubmitInfo* s) {
			if (n>64) { Lost(p.window); return; }
			for (uint32_t i=0;i<n;++i) Row(p,kind,0,q,batch,Bits(s[i].semaphore),i,s[i].value,sid);
		};
		write("wait-value",b.waitSemaphoreInfoCount,b.pWaitSemaphoreInfos);
		write("signal-value",b.signalSemaphoreInfoCount,b.pSignalSemaphoreInfos);
	}
}
template<class Info> Submission Before(U q,uint32_t n,const Info* batch) {
	if (!WatchingQueues()) return {};
	std::lock_guard lock(mutex);
	Submission s{++submit_serial,tail.load()};
	for (unsigned w=1; w<=opened; ++w) if (s.mask & (1u<<w)) {
		auto& win=windows[w];
		if (++win.submits > 256) {
			Lost(w);
			tail.fetch_and(~(1u<<w));
			s.mask &= ~(1u<<w);
			continue;
		}
		Position p{w,win.tags,{}};
		++win.submitting;
		Row(p,"submit",0,q,0,0,0,n,s.id);
		// No dependency graph is inferred from semaphores. A foreign queue always remains unknown.
		if (n>64) { Lost(w); continue; }
		for (uint32_t j=0; j<n; ++j) {
			const auto& b=batch[j];
			Semaphores(p,s.id,q,j,b);
			uint32_t count;
			if constexpr (requires { b.commandBufferCount; }) count=b.commandBufferCount;
			else count=b.commandBufferInfoCount;
			if (count>256) { Lost(w); continue; }
			for (uint32_t k=0; k<count; ++k) {
				U cb;
				if constexpr (requires { b.pCommandBuffers; }) cb=Bits(b.pCommandBuffers[k]);
				else cb=Bits(b.pCommandBufferInfos[k].commandBuffer);
				Row(p,"submit-cb",cb,q,j,0,k,!!(Interests(cb)&(1u<<w)),s.id);
			}
		}
	}
	return s;
}
template<class Info> void After(Submission s,VkResult result,uint32_t n,const Info* batch) {
	if (!s.mask) return;
	std::lock_guard lock(mutex);
	for (unsigned w=1;w<=opened;++w) if (s.mask&(1u<<w))
		Row({w},"submit-result",0,0,0,0,0,static_cast<U>(result),s.id);
	if (result==VK_SUCCESS && n<=64) for (uint32_t j=0;j<n;++j) {
		const auto& b=batch[j];
		if constexpr (requires { b.pCommandBuffers; }) {
			if (b.commandBufferCount<=256)
				for (uint32_t k=0;k<b.commandBufferCount;++k) Forget(Bits(b.pCommandBuffers[k]));
		} else if (b.commandBufferInfoCount<=256)
			for (uint32_t k=0;k<b.commandBufferInfoCount;++k) Forget(Bits(b.pCommandBufferInfos[k].commandBuffer));
	}
	for (unsigned w=1;w<=opened;++w) if (s.mask&(1u<<w)) { --windows[w].submitting; Drain(w); }
}
#define JOURNAL_SUBMIT(name,Info) \
	inline PFN_vk##name orig##name; \
	inline VKAPI_ATTR VkResult VKAPI_CALL name(VkQueue q,uint32_t n,const Info* b,VkFence f) { \
		auto s=Before(Bits(q),n,b); auto result=orig##name(q,n,b,f); After(s,result,n,b); return result; \
	}
JOURNAL_SUBMIT(QueueSubmit,VkSubmitInfo)
JOURNAL_SUBMIT(QueueSubmit2,VkSubmitInfo2)
JOURNAL_SUBMIT(QueueSubmit2KHR,VkSubmitInfo2)
#undef JOURNAL_SUBMIT

template<class Dispatcher> void Install(Dispatcher& d, VkQueue main_queue) {
	if (!Enabled()) return;
	primary=Bits(main_queue);
#define INSTALL(field,original,wrapper) if (d.field && d.field != static_cast<decltype(d.field)>(wrapper)) { original=d.field; d.field=wrapper; }
#define INSTALL_CMD(name) INSTALL(vk##name,name::original,(&name::Call))
	JOURNAL_COMMANDS(INSTALL_CMD)
	JOURNAL_STATE_COMMANDS(INSTALL_CMD)
#undef INSTALL_CMD
	INSTALL(vkBeginCommandBuffer,begin_cb,Begin)
	INSTALL(vkQueueSubmit,origQueueSubmit,QueueSubmit)
	INSTALL(vkQueueSubmit2,origQueueSubmit2,QueueSubmit2)
	INSTALL(vkQueueSubmit2KHR,origQueueSubmit2KHR,QueueSubmit2KHR)
#undef INSTALL
	std::fprintf(stderr,"[980b-cmd-install] main=%llu\n",(unsigned long long)primary);
}
#undef JOURNAL_COMMANDS
#undef JOURNAL_STATE_COMMANDS
} // namespace Libs::Graphics::PhysicalJournal::Vulkan

// Saros-Recomp modified this file for the November 30, 2026 Windows performance profiles.
