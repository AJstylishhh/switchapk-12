#ifndef SA_NATIVELOADER_H
#define SA_NATIVELOADER_H

#include "../core/common.h"

struct VMThread;
typedef struct VMThread VMThread;

/* Opaque handle to a loaded library (SaLib). */
typedef struct SaLib SaLib;

/*
 * Load a library by name from the current APK (lib/<abi>/name) or from a path.
 * Returns the library or NULL; on failure err is filled (if provided).
 */
SaLib *nativeloader_dlopen(const char *name, char *err, size_t errlen);

/* Look up a symbol in a library (or its dependency tree). */
void *nativeloader_dlsym(SaLib *lib, const char *name);

/* Release a reference; unmaps when the last reference is gone. */
void nativeloader_dlclose(SaLib *lib);

/* The library that contains addr, or NULL. Used by dladdr. */
SaLib *nativeloader_lib_for(const void *addr);

/* Walk loaded libraries like dl_iterate_phdr. */
typedef int (*NlPhdrCb)(struct dl_phdr_info *info, size_t size, void *data);
int nativeloader_iterate_phdr(NlPhdrCb cb, void *data);

/*
 * High-level path used by the VM: resolve name (possibly "libfoo.so" or a path),
 * load it, run constructors and JNI_OnLoad if present. is_lib is true for System.loadLibrary.
 */
const char *nativeloader_load_library(VMThread *t, const char *name, bool is_lib);

/* Symbol lookup used by the relocation engine and by JNI RegisterNatives. */
void *shim_lookup(const char *name);

/* ProcessBuilder / Runtime.exec support: wrap a new thread so it stays in the child process. */
void nl_proc_wrap_thread(void *(**fn)(void *), void **arg);

/* Enter/leave a VM critical section around JNI or native callbacks. */
typedef struct NlVm {
    VMThread *t;
    int depth;
} NlVm;
bool nl_vm_enter(NlVm *c);
void nl_vm_leave(NlVm *c);

/* Called by native code through a stub when it reaches an import nothing provides. */
uintptr_t loader_unresolved_trap(const char *name);

/* Call on a thread before it runs APK native code (see elf_loader.c). */
void loader_thread_init(void);

#endif
