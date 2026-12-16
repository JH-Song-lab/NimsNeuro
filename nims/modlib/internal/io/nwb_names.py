"""Names the NIMS NWB writer uses and the NWB reader recognises (shared by both)."""

NIMS_EVENTS = "events"  # EventsTable in /events written by the NIMS NWB writer (AnnotationSeries in /acquisition before)
NIMS_EVENTS_DESCRIPTION = "Recording events exported by NIMS (timestamps in s, data = event label)"  # the old series
NIMS_EVENTS_TABLE_DESCRIPTION = ("Recording events exported by NIMS: timestamp (s), duration (s, 0 = a point event), "
                                 "label, kind (where in the source file the event came from), channel (the channel id "
                                 "of an event of one channel, empty = a common event)")
