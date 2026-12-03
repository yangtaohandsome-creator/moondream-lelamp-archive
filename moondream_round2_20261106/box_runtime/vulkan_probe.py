#!/usr/bin/env python3
"""Read-only Vulkan physical-device enumeration; does not create a logical device."""
import ctypes as C
import ctypes.util
import json
import os


class ApplicationInfo(C.Structure):
    _fields_ = [("sType", C.c_uint32), ("pNext", C.c_void_p),
                ("pApplicationName", C.c_char_p), ("applicationVersion", C.c_uint32),
                ("pEngineName", C.c_char_p), ("engineVersion", C.c_uint32),
                ("apiVersion", C.c_uint32)]


class InstanceCreateInfo(C.Structure):
    _fields_ = [("sType", C.c_uint32), ("pNext", C.c_void_p), ("flags", C.c_uint32),
                ("pApplicationInfo", C.POINTER(ApplicationInfo)),
                ("enabledLayerCount", C.c_uint32), ("ppEnabledLayerNames", C.c_void_p),
                ("enabledExtensionCount", C.c_uint32), ("ppEnabledExtensionNames", C.c_void_p)]


class MemoryType(C.Structure):
    _fields_ = [("propertyFlags", C.c_uint32), ("heapIndex", C.c_uint32)]


class MemoryHeap(C.Structure):
    _fields_ = [("size", C.c_uint64), ("flags", C.c_uint32)]


class MemoryProperties(C.Structure):
    _fields_ = [("memoryTypeCount", C.c_uint32), ("memoryTypes", MemoryType * 32),
                ("memoryHeapCount", C.c_uint32), ("memoryHeaps", MemoryHeap * 16)]


class ExtensionProperties(C.Structure):
    _fields_ = [("extensionName", C.c_char * 256), ("specVersion", C.c_uint32)]


class DeviceIDProperties(C.Structure):
    _fields_ = [("sType", C.c_uint32), ("pNext", C.c_void_p),
                ("deviceUUID", C.c_ubyte * 16), ("driverUUID", C.c_ubyte * 16),
                ("deviceLUID", C.c_ubyte * 8), ("deviceNodeMask", C.c_uint32),
                ("deviceLUIDValid", C.c_uint32)]


class DeviceProperties2(C.Structure):
    _fields_ = [("sType", C.c_uint32), ("pNext", C.c_void_p), ("properties", C.c_ubyte * 4096)]


def version(value):
    return f"{value >> 22}.{(value >> 12) & 1023}.{value & 4095}"


def probe():
    vk = C.CDLL(ctypes.util.find_library("vulkan") or "libvulkan.so.1")
    vk.vkCreateInstance.argtypes = [C.POINTER(InstanceCreateInfo), C.c_void_p, C.POINTER(C.c_void_p)]
    vk.vkCreateInstance.restype = C.c_int32
    vk.vkDestroyInstance.argtypes = [C.c_void_p, C.c_void_p]
    vk.vkEnumeratePhysicalDevices.argtypes = [C.c_void_p, C.POINTER(C.c_uint32), C.POINTER(C.c_void_p)]
    vk.vkEnumeratePhysicalDevices.restype = C.c_int32
    vk.vkGetPhysicalDeviceProperties.argtypes = [C.c_void_p, C.c_void_p]
    vk.vkGetPhysicalDeviceProperties2.argtypes = [C.c_void_p, C.POINTER(DeviceProperties2)]
    vk.vkGetPhysicalDeviceMemoryProperties.argtypes = [C.c_void_p, C.POINTER(MemoryProperties)]
    vk.vkEnumerateDeviceExtensionProperties.argtypes = [C.c_void_p, C.c_void_p, C.POINTER(C.c_uint32), C.POINTER(ExtensionProperties)]
    app = ApplicationInfo(0, None, b"moondream-round2-preflight", 1, None, 0, (1 << 22) | (1 << 12))
    info = InstanceCreateInfo(1, None, 0, C.pointer(app), 0, None, 0, None)
    instance = C.c_void_p()
    result = vk.vkCreateInstance(C.byref(info), None, C.byref(instance))
    if result != 0:
        raise RuntimeError(f"vkCreateInstance returned {result}")
    devices = []
    try:
        count = C.c_uint32()
        result = vk.vkEnumeratePhysicalDevices(instance, C.byref(count), None)
        if result != 0:
            raise RuntimeError(f"vkEnumeratePhysicalDevices returned {result}")
        handles = (C.c_void_p * count.value)()
        vk.vkEnumeratePhysicalDevices(instance, C.byref(count), handles)
        for index, handle in enumerate(handles):
            # vkGetPhysicalDeviceProperties writes the standard struct. A generously
            # sized raw buffer avoids depending on the platform-specific limits tail.
            props = C.create_string_buffer(4096)
            vk.vkGetPhysicalDeviceProperties(handle, props)
            device_id = DeviceIDProperties()
            device_id.sType = 1000071004
            props2 = DeviceProperties2()
            props2.sType = 1000059001
            props2.pNext = C.cast(C.pointer(device_id), C.c_void_p)
            vk.vkGetPhysicalDeviceProperties2(handle, C.byref(props2))
            u32 = C.cast(props, C.POINTER(C.c_uint32))
            memory = MemoryProperties()
            vk.vkGetPhysicalDeviceMemoryProperties(handle, C.byref(memory))
            extension_count = C.c_uint32()
            vk.vkEnumerateDeviceExtensionProperties(handle, None, C.byref(extension_count), None)
            extensions = (ExtensionProperties * extension_count.value)()
            vk.vkEnumerateDeviceExtensionProperties(handle, None, C.byref(extension_count), extensions)
            devices.append({
                "index": index, "api_version": version(u32[0]), "driver_version_raw": u32[1],
                "vendor_id": f"0x{u32[2]:04x}", "device_id": f"0x{u32[3]:04x}",
                "device_type": {0: "other", 1: "integrated", 2: "discrete", 3: "virtual", 4: "cpu"}.get(u32[4], str(u32[4])),
                "name": props.raw[20:276].split(b"\0", 1)[0].decode("utf-8", "replace"),
                "device_uuid": bytes(device_id.deviceUUID).hex(), "driver_uuid": bytes(device_id.driverUUID).hex(),
                "memory_heaps": [{"size_bytes": h.size, "flags": h.flags} for h in memory.memoryHeaps[:memory.memoryHeapCount]],
                "memory_types": [{"flags": t.propertyFlags, "heap_index": t.heapIndex} for t in memory.memoryTypes[:memory.memoryTypeCount]],
                "device_extensions": sorted(x.extensionName.decode() for x in extensions),
            })
    finally:
        vk.vkDestroyInstance(instance, None)
    return {"VK_DRIVER_FILES": os.getenv("VK_DRIVER_FILES"), "VK_ICD_FILENAMES": os.getenv("VK_ICD_FILENAMES"),
            "logical_device_created": False, "devices": devices}


if __name__ == "__main__":
    print(json.dumps(probe(), ensure_ascii=False, indent=2))
