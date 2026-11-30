# Ascend DVPP procfs crash repair

Date: 2026-11-23 (Asia/Shanghai)

## Finding

The 2026-11-23 kernel panic showed a `grep` process in `proc_reg_open → seq_lseek → mutex_lock`, with a null access at `0x38`. The running HCE kernel is `5.10.0-136.12.0.86.r1526_92.hce2.aarch64`, while the loaded `drv_dvpp_cmdlist` module reports vermagic `5.10.0-60.18.0.50.r865_35.hce2.aarch64`.

In `dvpp_cmdlist_proc.c`, `/proc/dvpp_cmdlist` was registered with `ka_file_operations_t` and a `.llseek = ka_fs_seq_lseek` entry. On kernels >= 5.6, the local compatibility header defines `ka_procfs_ops_t` as `struct proc_ops`; `proc_create()` therefore received the wrong callback-table layout. A clean compile against the current kernel reproduced the incompatible-pointer warning at this call. This matches the panic stack, though the vmcore did not independently identify the exact proc path opened by `grep`.

## Change

The smallest source correction uses the existing compatibility macros and procfs type:

```diff
-static const ka_file_operations_t dvpp_cmdlist_proc_ops = {
-    .open = dvpp_cmdlist_proc_open,
-    .read = ka_fs_seq_read,
-    .write = dvpp_cmdlist_proc_write,
-    .llseek = ka_fs_seq_lseek,
-    .release = ka_fs_single_release
+static const ka_procfs_ops_t dvpp_cmdlist_proc_ops = {
+    ka_fs_init_pf_open(dvpp_cmdlist_proc_open)
+    ka_fs_init_pf_read(ka_fs_seq_read)
+    ka_fs_init_pf_write(dvpp_cmdlist_proc_write)
+    ka_fs_init_pf_lseek(ka_fs_seq_lseek)
+    ka_fs_init_pf_release(ka_fs_single_release)
 };
```

The build used the HCE kernel-devel RPM matching the running kernel (signature/digests verified, extracted under `/tmp`, not installed), and the vendor DKMS settings `TARGET_PRODUCT=cloud`, `TARGET_CHIP_ID=hi1980b`, and `Driver_Install_Mode=normal`. Vendor symbol versions were assembled from the currently installed Ascend modules and `ksecurec` to allow strict modpost resolution.

## Verification

- Before the change, compiling `proc/dvpp_cmdlist_proc.o` against the current kernel emitted `passing argument 4 of proc_create from incompatible pointer type`.
- After the change, the object compile emitted no incompatible-pointer warning.
- The complete `drv_dvpp_cmdlist.ko` build completed with exit status 0 and no unresolved-symbol/modpost warnings.
- The built module reports the exact running-kernel vermagic and dependencies available in the installed module tree.
- All 66 imported symbol CRCs match the current kernel and currently installed Ascend module symbol tables.
- After vendor-style stripping, the new module size is 259,616 bytes (the current one is 257,728 bytes).
- Before activation, all eight NPUs reported `OK`, AICore utilization was 0%, no NPU processes were listed, and the DVPP module reference count was 0. Only the monitoring process held `/dev/davinci_manager`.
- Reloaded `drv_dvpp_cmdlist` with `modprobe -r` followed by `modprobe`; `dmesg` also shows `ts_agent` briefly exited and reinitialized during dependency handling. No whole-device restart was performed. The loaded module srcversion now matches the rebuilt module (`ABB3E4BC0C4411FA246C0A7`).
- Runtime regression checks passed: read 32 bytes from `/proc/dvpp_cmdlist`, seek to offset zero and read the same bytes again, then `grep -q 'Welcome To Dvpp Cmldist Proc.' /proc/dvpp_cmdlist`.
- After reload, all eight NPUs still reported `OK` with no running processes.

The full build still prints unrelated existing warnings in `memory/dvpp_mem_allocater_dma.c` about pointer/integer conversions and C90 declaration placement; this repair did not change that code.

## Deployment state

The corrected source is installed at `/usr/local/Ascend/driver/kernel/dvpp_cmdlist/proc/dvpp_cmdlist_proc.c`; the corrected module is installed at `/lib/modules/5.10.0-136.12.0.86.r1526_92.hce2.aarch64/updates/drv_dvpp_cmdlist.ko`. `depmod -a` completed, and the rebuilt module is active. The complete device was not rebooted. Original source and module, the fixed module, symbol table, build logs, and checksums are backed up under `/var/backups/ascend-dvpp/2026-11-23/`.

## Rollback

Restore the original `dvpp_cmdlist_proc.c` and `drv_dvpp_cmdlist.ko` from the dated backup directory, then run `depmod -a 5.10.0-136.12.0.86.r1526_92.hce2.aarch64`. If the new module fails at next boot, boot into the previous kernel/driver recovery path and restore the backup before starting Ascend services.

## Remaining validation

This fixes the identified `drv_dvpp_cmdlist` procfs callback-table mismatch. Other Ascend modules still report older vermagic values, so the wider driver stack should be kept on the supported kernel/driver package combination; this targeted repair does not rebuild the rest of that stack. A vendor driver reinstall may overwrite this manual source/module change.
